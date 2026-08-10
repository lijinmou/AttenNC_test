import torchada
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, GCNConv, GATConv
from torch_geometric.data import Data, Batch
import numpy as np
import os
import random
from collections import deque

# 添加 ReplayBuffer 类
class ReplayBuffer:
    """经验回放缓冲区，用于存储DQN训练所需的经验"""
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        """
        存储一条经验
        
        参数:
            state: 当前状态 (Graph Data)
            action: 执行的动作 (Tensor)
            reward: 获得的奖励 (float)
            next_state: 下一状态 (Graph Data)
            done: 是否结束 (bool)
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        """从缓冲区采样一批经验"""
        return random.sample(self.buffer, min(len(self.buffer), batch_size))
    
    def __len__(self):
        return len(self.buffer)

class GNNEncoder(nn.Module):
    """图神经网络编码器，专门用于处理动态变化的局部图结构"""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super(GNNEncoder, self).__init__()
        
        # 保存参数
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout_rate = dropout
        
        # 使用动态图友好的GAT层
        self.conv1 = GATConv(input_dim, hidden_dim, heads=2, dropout=dropout, add_self_loops=True)
        self.conv2 = GATConv(hidden_dim * 2, hidden_dim, heads=1, dropout=dropout, add_self_loops=True)
        
        # MLP用于处理当前节点特征
        self.current_node_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # 动态图的注意力层
        self.dynamic_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 输出层
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.layer_norm1 = nn.LayerNorm(hidden_dim * 2)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        """
        完全并行的前向传播，同时处理多个图，并严格保证图间计算隔离
        
        参数:
            x: 节点特征 [num_nodes, input_dim]
            edge_index: 边索引 [2, num_edges]
            edge_attr: 边特征（可选）[num_edges, edge_dim]
            batch: 批处理指示器 [num_nodes]，指示每个节点属于哪个图
        """
        # 第一层图注意力
        x1 = self.conv1(x, edge_index, edge_attr)
        x1 = F.elu(self.layer_norm1(x1))
        x1 = self.dropout(x1)
        
        # 第二层图注意力
        x2 = self.conv2(x1, edge_index, edge_attr)
        x2 = F.elu(self.layer_norm2(x2))
        
        if batch is None:
            # 单图处理模式
            current_node_feat = x2[0]
            neighbor_feats = x2[1:] if x2.size(0) > 1 else None
            
            # 处理当前节点特征
            current_node_feat = self.current_node_mlp(current_node_feat)
            
            # 动态处理邻居特征
            if neighbor_feats is not None and neighbor_feats.size(0) > 0:
                attention_logits = self.dynamic_attention(neighbor_feats)
                attention_weights = F.softmax(attention_logits, dim=0)
                aggregated_neighbor_feat = torch.sum(neighbor_feats * attention_weights, dim=0)
            else:
                aggregated_neighbor_feat = torch.zeros_like(current_node_feat)
            
            # 组合特征
            combined_feat = torch.cat([current_node_feat, aggregated_neighbor_feat], dim=0)
            
        else:
            # 批处理模式 - 使用更兼容的方式处理批处理数据
            num_nodes = x2.size(0)
            
            # 假设每个图的第一个节点是当前节点
            # 创建一个掩码来标识每个图的第一个节点
            first_nodes_mask = torch.zeros(num_nodes, device=x.device, dtype=torch.bool)
            
            if batch.dim() > 0:  # 确保batch不是标量
                # 找到每个图的第一个节点
                unique_batches = []
                first_indices = []
                
                # 手动实现找到每个batch的第一个节点索引
                for i in range(num_nodes):
                    batch_id = batch[i].item()
                    if batch_id not in unique_batches:
                        unique_batches.append(batch_id)
                        first_indices.append(i)
                        first_nodes_mask[i] = True
                
                num_graphs = len(unique_batches)
            else:
                # 如果batch是标量，则只有一个图
                first_nodes_mask[0] = True
                num_graphs = 1
            
            # 获取当前节点特征
            current_nodes = x2[first_nodes_mask]
            current_nodes = self.current_node_mlp(current_nodes)
            
            # 创建一个结果张量来存储每个图的输出
            combined_feat = torch.zeros(num_graphs, self.hidden_dim * 2, device=x.device)
            
            # 为每个图单独处理
            for g in range(num_graphs):
                if batch.dim() > 0:
                    # 找到当前图的所有节点
                    graph_mask = batch == unique_batches[g]
                    # 当前节点是该图的第一个节点
                    current_node_idx = first_indices[g]
                else:
                    # 只有一个图的情况
                    graph_mask = torch.ones(num_nodes, device=x.device, dtype=torch.bool)
                    current_node_idx = 0
                
                # 排除当前节点，只保留邻居节点
                neighbor_mask = graph_mask.clone()
                neighbor_mask[current_node_idx] = False
                
                # 获取邻居特征
                neighbor_feats = x2[neighbor_mask]
                
                # 如果有邻居节点，计算注意力权重
                if neighbor_feats.size(0) > 0:
                    attention_logits = self.dynamic_attention(neighbor_feats)
                    attention_weights = F.softmax(attention_logits, dim=0)
                    aggregated_neighbor_feat = torch.sum(neighbor_feats * attention_weights, dim=0)
                else:
                    # 没有邻居节点，使用零向量
                    aggregated_neighbor_feat = torch.zeros_like(current_nodes[g])
                
                # 组合当前节点特征和聚合的邻居特征
                combined_feat[g] = torch.cat([current_nodes[g], aggregated_neighbor_feat], dim=0)
        
        # 输出层
        out = self.output_mlp(combined_feat)
        
        return out

class GNNMARL(nn.Module):
    """支持动态图的单节点DQN模型"""

    def __init__(self, node_feature_dim, edge_feature_dim=None, hidden_dim=64, embedding_dim=32, dropout=0.1,
                 learning_rate=1e-3, gamma=0.99, buffer_size=10000, batch_size=32, target_update_freq=10):
        super(GNNMARL, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.update_count = 0

        # 使用改进的GNN编码器
        self.encoder = GNNEncoder(
            input_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,
            dropout=dropout
        )
        
        # Q网络：直接从编码器的输出预测Q值
        self.q_network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)  # 输出2个Q值：[不编码Q值, 编码Q值]
        )
        
        # 初始化Q值偏置，使不编码概率更大
        with torch.no_grad():
            self.q_network[-1].bias.data = torch.tensor([0.5, -0.5], dtype=torch.float)

        # 目标网络
        self.target_encoder = GNNEncoder(
            input_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,
            dropout=dropout
        )
        
        self.target_q_network = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )
        
        # 初始化目标网络
        self.update_target_network()
        
        # 禁用目标网络的梯度
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_q_network.parameters():
            param.requires_grad = False
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + 
            list(self.q_network.parameters()),
            lr=learning_rate
        )
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(buffer_size)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        """
        前向传播，返回当前节点的动作Q值
        
        参数:
            x: 节点特征 [num_nodes, feature_dim]
            edge_index: 边索引
            edge_attr: 边特征（可选）
            batch: 批处理指示器（可选）
            
        返回:
            当前节点的Q值 [2]（不编码和编码的Q值）
        """
        # 获取图嵌入
        embedding = self.encoder(x, edge_index, edge_attr, batch)
        
        # 计算Q值
        q_values = self.q_network(embedding)
        
        return q_values

    def get_target_q_values(self, x, edge_index, edge_attr=None, batch=None):
        """使用目标网络计算Q值"""
        with torch.no_grad():
            # 获取图嵌入
            embedding = self.target_encoder(x, edge_index, edge_attr, batch)
            
            # 计算Q值
            q_values = self.target_q_network(embedding)
        
        return q_values

    def update_target_network(self):
        """更新目标网络的参数"""
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        self.target_q_network.load_state_dict(self.q_network.state_dict())

    def select_action(self, x, edge_index, edge_attr=None, batch=None, epsilon=0.1):
        """
        使用epsilon-greedy策略为当前节点选择动作
        
        参数:
            x: 节点特征
            edge_index: 边索引
            edge_attr: 边特征（可选）
            batch: 批处理指示器（可选）
            epsilon: 探索率
            
        返回:
            选择的动作 (0: 不编码, 1: 编码)
        """
        # 获取当前节点的Q值
        q_values = self.forward(x, edge_index, edge_attr, batch)
        
        # 对当前节点进行决策
        if random.random() < epsilon:
            # 随机探索
            return torch.tensor(random.randint(0, 1), dtype=torch.long)
        else:
            # 贪婪选择
            return torch.argmax(q_values)
    
    # 添加经验存储函数
    def remember(self, state, action, reward, next_state, done):
        """
        存储经验到回放缓冲区
        
        参数:
            state: 当前状态 (Graph Data)
            action: 执行的动作 (Tensor)
            reward: 获得的奖励 (float)
            next_state: 下一状态 (Graph Data)
            done: 是否结束 (bool)
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    # 添加DQN更新函数
    def update(self, device='cpu'):
        """
        更新网络参数，支持动态图结构的批处理更新
        
        通过 Batch 对象处理不同大小的图，实现真正的批处理
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        
        # 从回放缓冲区采样
        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # 创建批处理数据
        batch_states = Batch.from_data_list(states)
        batch_next_states = Batch.from_data_list(next_states)
        
        # 将数据移到指定设备
        batch_states = batch_states.to(device)
        batch_next_states = batch_next_states.to(device)
        actions = torch.tensor(actions, dtype=torch.long, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        dones = torch.tensor(dones, dtype=torch.float, device=device)

        # 计算当前状态的Q值（批处理）
        current_q_values = self.forward(
            batch_states.x,
            batch_states.edge_index,
            batch_states.edge_attr if hasattr(batch_states, 'edge_attr') else None,
            batch_states.batch  # 添加批处理指示器
        )
        
        # 计算下一状态的Q值（批处理）
        with torch.no_grad():
            next_q_values = self.get_target_q_values(
                batch_next_states.x,
                batch_next_states.edge_index,
                batch_next_states.edge_attr if hasattr(batch_next_states, 'edge_attr') else None,
                batch_next_states.batch  # 添加批处理指示器
            )
        
        # 根据批处理大小重塑Q值
        current_q_values = current_q_values.view(self.batch_size, -1)
        next_q_values = next_q_values.view(self.batch_size, -1)
        
        # 计算当前动作的Q值
        current_action_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算下一状态的最大Q值
        next_max_q = next_q_values.max(1)[0]
        
        # 计算目标Q值
        target_q = rewards + self.gamma * (1 - dones) * next_max_q
        
        # 计算损失
        loss = F.mse_loss(current_action_q, target_q.detach())
        
        # 执行优化
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # 更新目标网络
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.update_target_network()
        
        return loss.item()

    def save_model(self, path):
        """保存模型到指定路径"""
        directory = os.path.dirname(path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        
        # 修改保存内容，增加目标网络参数
        save_dict = {
            'encoder': self.encoder.state_dict(),
            'q_network': self.q_network.state_dict(),
            'target_encoder': self.target_encoder.state_dict(),
            'target_q_network': self.target_q_network.state_dict()
        }
        
        torch.save(save_dict, path)
        print(f"模型已保存到：{path}")

    def load_model(self, path):
        """从指定路径加载模型"""
        if not os.path.exists(path):
            print(f"模型文件不存在：{path}")
            return False
            
        try:
            # 检测是否可以使用CUDA
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"正在使用{device}设备加载模型...")
            
            # 加载模型文件,并指定map_location
            checkpoint = torch.load(path, map_location=device)
            
            # 加载网络参数
            self.encoder.load_state_dict(checkpoint['encoder'])
            self.q_network.load_state_dict(checkpoint['q_network'])
            
            # 如果保存的模型包含目标网络参数，则加载
            if 'target_encoder' in checkpoint and 'target_q_network' in checkpoint:
                self.target_encoder.load_state_dict(checkpoint['target_encoder'])
                self.target_q_network.load_state_dict(checkpoint['target_q_network'])
            else:
                # 否则，从当前网络复制参数
                self.update_target_network()
                
            print(f"成功从{path}加载模型")
            return True
        except Exception as e:
            print(f"加载模型失败！错误信息：{str(e)}")
            return False
            
    # 添加网络加载方法的别名，与其他代码保持一致
    def load_network(self, path):
        """load_model的别名"""
        return self.load_model(path)
        
    def save_network(self, path):
        """save_model的别名"""
        self.save_model(path)

    def get_buffer_size(self):
        """获取经验回放缓冲区中当前存储的经验数量"""
        return len(self.replay_buffer)

def normalize_features_single(features, mean=None, std=None):
    """
    对单个样本的节点特征或边特征进行归一化。
    features: np.ndarray 或 torch.Tensor，形状为[num_nodes/num_edges, feature_dim]
    mean/std: 可选，若为None则自动计算
    返回归一化后的特征、均值、标准差
    """
    arr = features.cpu().numpy() if torch.is_tensor(features) else np.asarray(features)
    if mean is None:
        mean = arr.mean(axis=0)
    if std is None:
        std = arr.std(axis=0) + 1e-8
    normed = (arr - mean) / std
    return normed, mean, std
