import random
import numpy as np
import torchada
import torch
import time
import datetime
import copy  # 添加copy模块用于深拷贝
import pandas as pd  # 添加pandas库用于数据处理
torch.backends.cudnn.enabled = False
np.set_printoptions(threshold=np.inf)
from collections import deque
from utils.dqn_S import *
from utils.dqn_R import *
from node import *
import pickle
import argparse
# import matplotlib.pyplot as plt
import os
import math
import data_processor
# from tensorboardX import SummaryWriter
from config_parser import load_config
from utils.gnn_model import GNNMARL
from torch_geometric.data import Data  # 添加 Data 类的导入
# from utils.ppo_algorithm import PPOAgent, ppo_update
# os.environ["CUDA_VISIBLE_DEVICES"] = "False"
seed = 555
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# writer1 = SummaryWriter(log_dir='reward')

def act_noise(q, action_size, epsilon):
    rd = np.random.rand()
    # print('rd', rd, 'ep', epsilon)
    if rd <= epsilon:
        # print('action_size', action_size)
        a = random.randrange(action_size)
        # print('a', a)
        return int(a)
    return int(np.argmax(q))


def act(q):
    return int(np.argmax(q))


def finite_field_rank(matrix, field_size):
    """使用模 ``field_size`` 的高斯消元计算有限域 GF(field_size) 上的矩阵秩。

    当前配置中的 ``action_size=2``，因此实际计算在 GF(2) 上进行。
    该实现要求 field_size 是素数，以保证每个非零元素都有模逆元。
    """
    if not isinstance(field_size, (int, np.integer)) or field_size < 2:
        raise ValueError("field_size 必须是大于等于 2 的素数")

    # 模 p 高斯消元需要 p 为素数；当前 action_size=2 满足该条件。
    for divisor in range(2, math.isqrt(int(field_size)) + 1):
        if field_size % divisor == 0:
            raise ValueError(
                f"field_size={field_size} 不是素数，当前实现仅支持素域 GF(p)"
            )

    array = np.asarray(matrix)
    if array.size == 0:
        return 0
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("matrix 必须是二维矩阵")
    if not np.all(np.isfinite(array)) or not np.all(array == np.rint(array)):
        raise ValueError("有限域矩阵中的元素必须是有限整数")

    reduced = np.mod(array.astype(np.int64), field_size)
    row_count, column_count = reduced.shape
    rank = 0

    for column in range(column_count):
        pivot_candidates = np.flatnonzero(reduced[rank:, column])
        if pivot_candidates.size == 0:
            continue

        pivot_row = rank + int(pivot_candidates[0])
        if pivot_row != rank:
            reduced[[rank, pivot_row]] = reduced[[pivot_row, rank]]

        pivot_inverse = pow(int(reduced[rank, column]), -1, int(field_size))
        reduced[rank] = (reduced[rank] * pivot_inverse) % field_size

        for row in range(row_count):
            if row != rank and reduced[row, column] != 0:
                factor = reduced[row, column]
                reduced[row] = (reduced[row] - factor * reduced[rank]) % field_size

        rank += 1
        if rank == row_count:
            break

    return rank


def p_xor(p1, p2):
    p_new = np.zeros(K)
    for i in range(K):
        if p1[i] == p2[i]:
            p_new[i] = 0
        else:
            p_new[i] = 1
    return p_new


class NodeEfficiencyStats:
    def __init__(self):
        self.coding_counts = {i: 0 for i in range(20)}  # 记录不同L值下的编码次数
        self.coding_success = {i: 0 for i in range(20)}  # 记录不同L值下成功提升秩的次数
        self.gnn_decision_counts = {i: 0 for i in range(20)}  # 记录不同L值下GNN决策次数
        self.gnn_skip_encoding = {i: 0 for i in range(20)}  # 记录GNN决策避免编码的次数
        self.optimal_L = 3  # 默认阈值
        self.update_window = deque(maxlen=100)  # 滑动窗口记录最近的编码效果
        self.gnn_window = deque(maxlen=100)  # 滑动窗口记录GNN决策效果
        
    def update_stats(self, L, success):
        """更新编码统计"""
        self.coding_counts[L] = self.coding_counts.get(L, 0) + 1
        if success:
            self.coding_success[L] = self.coding_success.get(L, 0) + 1
        
        # 记录到滑动窗口
        self.update_window.append((L, success))
        
    def update_gnn_stats(self, L, decision, actual_encoded_count):
        """
        更新GNN决策统计
        L: 当前编码包数量
        decision: GNN的决策 (0=不编码, 1=编码)
        actual_encoded_count: 如果决定编码，实际编码的次数
        """
        self.gnn_decision_counts[L] = self.gnn_decision_counts.get(L, 0) + 1
        
        # 如果GNN决定不编码，记录节省的编码次数
        if decision == 0:
            self.gnn_skip_encoding[L] = self.gnn_skip_encoding.get(L, 0) + L
            self.gnn_window.append((L, L))  # 记录节省了L次编码
        else:
            # 如果GNN决定编码，则认为没有节省任何编码操作
            # 因为即使只是决定某些包是否异或，仍然需要遍历所有L个包
            self.gnn_window.append((L, 0))  # 没有节省编码次数
            
    def get_efficiency_ratio(self, L):
        """获取特定L值的编码效率"""
        count = self.coding_counts.get(L, 0)
        if count == 0:
            return 0
        return self.coding_success.get(L, 0) / count
    
    def update_optimal_L(self):
        """更新最优L阈值，基于开销平衡"""
        if len(self.update_window) < 50:  # 数据不足时保持默认值
            return
            
        cost_efficiency = {}
        
        # 分析每个L值的开销平衡
        for L in range(3, 11):  # 考虑合理范围的L值
            # 从GNN窗口获取在L值下GNN决策的开销节省情况
            L_gnn_records = [saved for l, saved in self.gnn_window if l == L]
            if not L_gnn_records:
                continue
                
            avg_saved_encodings = sum(L_gnn_records) / len(L_gnn_records)
            
            # GNN开销固定为1
            gnn_cost = 1
            
            # 如果使用GNN，潜在节省的编码开销
            # 注意：当GNN决定编码时，节省值为0，因为仍需遍历所有L个包
            potential_savings = avg_saved_encodings
            
            # 净收益 = 潜在节省 - GNN开销
            net_benefit = potential_savings - gnn_cost
            
            # 如果净收益为正，使用GNN是有利的
            if net_benefit > 0:
                cost_efficiency[L] = net_benefit
        
        # 找出净收益最大的L值作为阈值
        if cost_efficiency:
            self.optimal_L = min(cost_efficiency.keys())  # 选择最小的有效L值作为阈值
        
    def should_use_gnn(self, L):
        """判断是否应该使用GNN进行决策"""
        return L >= self.optimal_L


def forward_data(nodelist, links, neighbor_M, node_id, data, statistics_edge=None, node_efficiency_stats=None):
    sum = 0
    for i in range(len(data)):
        if data[i] > 0:
            break
        sum += 1
    if sum == len(data):
        # print('data0')
        nb_set = getneighborNum(nodelist, neighbor_M, node_id)
        reward = -extrinsic_reward * len(nb_set)
        return reward
    sum_reward = 0
    rank_increased = False  # 记录是否有秩增加
    
    for i in range(node_id + 1, len(neighbor_M)):
        if neighbor_M[node_id][i] == 1:
            rand = np.random.rand()
            # print('rand',rand)
            if rand > links[node_id][i]:
                if statistics_edge is not None:
                    statistics_edge[(node_id, i)]['loss_count'] += 1
                temp_memory = []
                l_m = len(nodelist[i].datamemory)
                for m in range(l_m):
                    temp_memory.append(nodelist[i].datamemory[m])
                rank1 = finite_field_rank(temp_memory, action_size)
                rece_data = np.zeros(K)
                for j in range(K):
                    rece_data[j] = data[j]
                temp_memory.append(rece_data)
                rank2 = finite_field_rank(temp_memory, action_size)
                if rank2 > rank1:
                    reward = extrinsic_reward
                    rank_increased = True
                else:
                    reward = -extrinsic_reward
                sum_reward += reward
                # print('rreward',reward)

            else:
                nodelist[i].receive_flag = True
                rank1 = finite_field_rank(nodelist[i].datamemory, action_size)
                rece_data = np.zeros(K)
                for j in range(K):
                    rece_data[j] = data[j]
                nodelist[i].datamemory.append(rece_data)
                rank2 = finite_field_rank(nodelist[i].datamemory, action_size)
                statistics_node[i]['code_rank'] = int(rank2)
                statistics_node[i]['code_packets'] = len(nodelist[i].datamemory)
                if rank2 > rank1:
                    if statistics_edge is not None:
                        statistics_edge[(node_id, i)]['rank_increase_count'] += 1
                    reward = extrinsic_reward
                    rank_increased = True
                else:
                    reward = -extrinsic_reward
                sum_reward += reward
                nodelist[i].packet.append(data)

                # print('rank1',rank1,'rank2',rank2)
                # print('reward', reward)
                # print('from_list_state', list_state)

                # print('relay_receievememory',nodelist[node_id-1].receivememory)
                # print('sendmemory',nodelist[node_id-1].sendmemory)

                l = nodelist[i].receivelen
                nodelist[i].receivememory[int(l % R)] = rece_data
                nodelist[i].receivelen = nodelist[i].receivelen + 1
                
    # 更新节点编码效率统计
    if node_efficiency_stats is not None and node_id > 0 and node_id < len(neighbor_M) - 1:
        current_L = min(nodelist[node_id].codelen, R)
        node_efficiency_stats[node_id].update_stats(current_L, rank_increased)
        node_efficiency_stats[node_id].update_optimal_L()
        
    return sum_reward

def calculate_reward(K, rank_add_des, rank_des):
    """
    计算源节点发送编码包的奖励值，基于两个因素：
    1. 对下一跳节点的秩增量贡献（rank_add_next）
    2. 对目的节点秩的增量贡献（rank_add_des）以及当前距离目标K的剩余差距

    参数：
    K (int): 编码包的长度
    rank_add_des (int): 目的节点的秩增量
    rank_des (int): 目的节点发送后的秩

    返回：
    float: 当前编码包的奖励值
    """
    # 计算发送前目的节点的秩
    previous_rank = rank_des - rank_add_des

    # 计算解码速度相关奖励项：增量乘以剩余差距
    term2 = rank_add_des * (K - previous_rank) / K

    # 总奖励：直接相加两部分贡献
    reward = term2

    return reward


def getneighborNum(nodelist, nb_M, node_id):
    num = []
    for i in range(node_id + 1, len(nb_M)):
        if nb_M[node_id][i] == 1:
            num.append(i)
    return num


# def calculate_reward_GNN(node_coding, GNN_action_coding):
#     """
#     比较node_coding和GNN_action_coding的每一位是否一致，计算奖励
#
#     参数:
#     node_coding (np.array): 节点编码数组
#     GNN_action_coding (np.array): GNN动作编码数组
#
#     返回:
#     np.array: 长度为node_num的奖励数组
#     """
#     node_num = len(node_coding)
#     rewards = np.zeros(node_num)
#
#     # 比较每一位
#     for i in range(1, node_num - 1):  # 跳过第一位和最后一位
#         if node_coding[i] == GNN_action_coding[i]:
#             rewards[i] = extrinsic_reward
#         else:
#             rewards[i] = -extrinsic_reward
#
#     # 确保第一位和最后一位的奖励为0
#     rewards[0] = 0
#     rewards[-1] = 0
#
#     return rewards
def calculate_reward_GNN(K, rank_add_des, rank_des, GNN_action):
    """
    计算源节点发送编码包的奖励值，基于两个因素：
    1. 对下一跳节点的秩增量贡献（rank_add_next）
    2. 对目的节点秩的增量贡献（rank_add_des）以及当前距离目标K的剩余差距

    参数：
    K (int): 编码包的长度
    rank_add_des (int): 目的节点的秩增量
    rank_des (int): 目的节点发送后的秩

    返回：
    float: 当前编码包的奖励值
    """
    # 计算发送前目的节点的秩
    previous_rank = rank_des - rank_add_des

    # 计算解码速度相关奖励项：增量乘以剩余差距
    term2 = (rank_add_des - 0.5 * GNN_action) * (K - previous_rank) / K

    # 总奖励：直接相加两部分贡献
    reward = term2

    return reward
# def calculate_reward_GNN(K, rank_add_des, rank_des):
#     """
#     计算基于GNN的奖励函数，返回一个长度为node_num的奖励数组
#
#     参数:
#     K: 编码包的长度
#     rank_add_des: 目的节点的秩增量
#     rank_des: 目的节点发送后的秩
#     encoding_flags: 编码的节点数量
#     node_num: 网络中的节点总数
#
#     返回:
#     np.array: 长度为node_num的奖励数组
#     """
#     # 计算发送前目的节点的秩
#     previous_rank = rank_des - rank_add_des
#     term2 = rank_add_des * (K - previous_rank) / K
#     N_enc = max(1, encoding_flags) / (node_num - 2)
#
#     # 添加惩罚项：如果rank_add_des=0，惩罚为1；否则为0
#     penalty = 1 if rank_add_des == 0 else 0
#
#     # 计算单个奖励值
#     reward_value = term2 / math.log(1 + N_enc) - penalty
#
#     # 创建一个长度为node_num的数组，每个元素都是相同的奖励值
#     rewards = np.ones(node_num) * reward_value
#
#     return rewards


if __name__ == "__main__":

    startTime = time.time()
    curr_time = datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    curr_path = os.path.dirname(os.path.abspath(__file__))
    config = load_config()
    node_num = config['node_num']
    neighbor_matrix = config['neighbor_matrix']
    edge_index = np.array(np.nonzero(neighbor_matrix))
    links = config['links']
    device = config['device']
    Max_s_f = config['Max_s_f']
    EPISODES = config['EPISODES']
    Max_test = config['Max_test']
    extrinsic_reward = config['extrinsic_reward']
    parallel_path = config['parallel_path']
    max_nb = config['max_nb']
    K = config['K']
    M = config['M']
    R = config['R']
    action_size = config['action_size']
    epsilon_period = config['epsilon_period']
    batch_size = config['batch_size']
    inital_epsilon = config['inital_epsilon']
    epsilon_min = config['epsilon_min']
    epsilon = config['epsilon']

    S_state_size = (R * parallel_path + 2) * K
    R_state_size = (R * max_nb + 2) * K

    source_id = 0
    max_buffer_size = config['max_buffer_size']
    
    # 修改为使用GNNMARL模型
    model = GNNMARL(
        node_feature_dim=3,      # 节点特征维度，从4改为3
        edge_feature_dim=2,      # 边特征维度
        hidden_dim=config['hidden_dim'],      # 隐藏层维度
        embedding_dim=32,        # 嵌入维度
        dropout=0.1,
        learning_rate=config['learning_rate'],
        gamma=config['gamma'],
        buffer_size=max_buffer_size,
        batch_size=batch_size,
        target_update_freq=10    # 目标网络更新频率
    ).to(device)
    
    agent_s = DQNAgent_S(S_state_size, config, device)
    agent_r = DQNAgent_R(R_state_size, config, device)
    agent_s = torch.compile(agent_s)
    agent_r = torch.compile(agent_r)
    os.makedirs(f"{curr_path}/result/", exist_ok=True)
    # model_save_path_s = "model_file_path_s.h5"
    # model_save_path_r = "model_file_path_r.h5"
    agent_r.load_network("./models/dqn_agent_r_min.pt")
    agent_s.load_network("./models/dqn_agent_s_min.pt")
    model.load_network("./models/gnn_model_dqn.pt")
    source_send_count_list = []
    avg_s_test = 0
    min_f = Max_s_f
    node_features = np.zeros((node_num, 3))
    # 初始化统计字典：每个节点维护下一跳的统计
    statistics_node = {i: {} for i in range(node_num)}
    
    # 初始化边统计字典：统计每条边的丢包和秩增加情况
    statistics_edge = {}
    for i in range(node_num):
        for j in range(node_num):
            if neighbor_matrix[i][j] == 1:
                statistics_edge[(i, j)] = {
                    'loss_count': 0,        # 丢包计数
                    'rank_increase_count': 0  # 秩增加计数
                }
    
    # 保存最近5个源节点发包的边统计历史
    edge_statistics_history = deque(maxlen=5)
    num_sourse_packet = 0
    for e in range(EPISODES):
        # 重置本轮统计
        for key in statistics_edge:
            statistics_edge[key]['loss_count'] = 0
            statistics_edge[key]['rank_increase_count'] = 0
        nodelist = []
        for i in range(node_num):
            node = NODE(K, R, i)
            nodelist.append(node)
        for i in range(node_num):
            statistics_node[i] = {
                'code_packets': 0,
                'code_rank': 0,
            }

        # start_send = True
        # s_f_num = 0
        # des_buffer = []
        # des_rank = 0
        # s_codelen = 0
        # data = np.zeros(K)
        # s_train_num = 0
        # r_train_num = 0
        # list_action = np.zeros(K)
        # list_state = []
        # list_n_state = []
        # list_len = 0
        # rank_des_buffer = 0
        # max_rank = 0

        # GNN_node_state = torch.zeros((node_num, 3))
        # GNN_edge_state = torch.zeros((edge_index.shape[1], 2))
        # edge_loss_count = np.zeros((node_num, node_num), dtype=np.int32)
        # edge_rank_increase_count = np.zeros((node_num, node_num), dtype=np.int32)
        # action = torch.zeros(node_num)
        # logprob_1 = torch.zeros(node_num)

        # value_1 = torch.tensor(0.0)
        # node_coding = np.zeros(node_num)
        # node_coding[0] = 1
        # while s_f_num < Max_s_f:
        #     if start_send:
        #         node_coding = np.zeros(node_num)
        #         node_coding[0] = 1

        #         for i in range(K):
        #             data[i] = 0
        #         nodelist[source_id].list_action = np.zeros(K)
        #         nodelist[source_id].list_state = []
        #         nodelist[source_id].list_n_state = []
        #         nodelist[source_id].list_len = 0
        #         nodelist[source_id].list_rewards = np.zeros(K)

        #         s_f_num += 1
        #         num_sourse_packet += 1
        #         k_data = np.zeros(K)
        #         pre_data = np.zeros(K)
        #         k_data[0] = 1
        #         state = np.zeros(S_state_size)
        #         state[0:K] = k_data
        #         state[K:2 * K] = pre_data
        #         neighbors = getneighborNum(nodelist, neighbor_matrix, source_id)
        #         for l in range(len(neighbors)):
        #             for i in range(R):
        #                 state[2 * K + l * R * K + i * K:2 * K + l * R * K + i * K + K] = nodelist[neighbors[l]].receivememory[i]

        #         for t in range(K):
        #             nodelist[source_id].list_len += 1
        #             nodelist[source_id].list_state.append(copy.deepcopy(state))
        #             xstate = np.resize(state, [1, S_state_size])
        #             with torch.no_grad():
        #                 q = agent_s.get_q_val(xstate)
        #             action = act_noise(q, action_size, agent_s.epsilon)
        #             nodelist[source_id].list_action[t] = action
        #             next_state = np.zeros(S_state_size)
        #             if t < K - 1:
        #                 k_data = np.zeros(K)
        #                 k_data[t + 1] = 1
        #                 pre_data[t] = action
        #                 next_state[0:K] = k_data
        #                 next_state[K:2 * K] = pre_data
        #                 neighbors = getneighborNum(nodelist, neighbor_matrix, source_id)
        #                 for l in range(len(neighbors)):
        #                     for i in range(R):
        #                         next_state[2 * K + l * R * K + i * K: 2 * K + l * R * K + i * K + K] = nodelist[neighbors[l]].receivememory[i]

        #             nodelist[source_id].list_n_state.append(copy.deepcopy(next_state))
        #             state = next_state
        #         for j in range(K):
        #             data[j] = nodelist[source_id].list_action[j]
        #         rewards = forward_data(nodelist, links, neighbor_matrix, source_id, data, statistics_edge)
        #         for j in range(nodelist[source_id].list_len):
        #             nodelist[source_id].list_rewards[j] = rewards

        #         nodelist[source_id].list_reward_obj.append(torch.tensor(rewards, dtype=torch.float32).clone().detach())
        #         start_send = False
        #     else:
        #         receive_sum = 0
        #         for i in range(node_num - 1):
        #             if nodelist[i].receive_flag:
        #                 nodelist[i].receive_flag = False
        #                 while len(nodelist[i].packet) > 0:
        #                     receive_sum += 1
        #                     last_data = nodelist[i].getpacket()

        #                     nodelist[i].list_action = np.zeros(K)
        #                     nodelist[i].list_state = []
        #                     nodelist[i].list_n_state = []
        #                     nodelist[i].list_len = 0
        #                     nodelist[i].list_rewards = np.zeros(K)

        #                     r_data = np.zeros(K)
        #                     for j in range(K):
        #                         r_data[j] = last_data[j]

        #                     nodelist[i].list_data_graph = []
        #                     nodelist[i].list_action_obj = []
        #                     nodelist[i].list_next_data_graph = []
        #                     nodelist[i].list_reward_obj = []
        #                     nodelist[i].gnn_list_len = 0

        #                     node_features = np.array([
        #                         [statistics_node[j]['code_packets'], statistics_node[j]['code_rank']]
        #                         for j in range(node_num)
        #                     ], dtype=np.float32)

        #                     next_hop_nodes = np.where(neighbor_matrix[i] == 1)[0]
        #                     local_nodes = np.concatenate(([i], next_hop_nodes))
        #                     num_local_nodes = len(local_nodes)

        #                     local_node_features = np.zeros((num_local_nodes, 3), dtype=np.float32)
        #                     for idx, node_id in enumerate(local_nodes):
        #                         local_node_features[idx, 0] = statistics_node[node_id]['code_packets']
        #                         local_node_features[idx, 1] = statistics_node[node_id]['code_rank']
        #                     local_node_features[0, 2] = 1.0

        #                     local_edge_index = []
        #                     local_edge_features = []
        #                     for idx, next_hop in enumerate(next_hop_nodes):
        #                         local_edge_index.append([0, idx + 1])
        #                         loss_count = 0
        #                         rank_increase_count = 0
        #                         for history in edge_statistics_history:
        #                             if (i, next_hop) in history:
        #                                 loss_count += history[(i, next_hop)]['loss_count']
        #                                 rank_increase_count += history[(i, next_hop)]['rank_increase_count']

        #                         if (i, next_hop) in statistics_edge:
        #                             loss_count += statistics_edge[(i, next_hop)]['loss_count']
        #                             rank_increase_count += statistics_edge[(i, next_hop)]['rank_increase_count']
        #                         local_edge_features.append([loss_count, rank_increase_count])

        #                     local_edge_index = torch.tensor(local_edge_index, dtype=torch.long).t() if local_edge_index else torch.zeros((2, 0), dtype=torch.long)
        #                     if len(local_edge_features) > 0:
        #                         local_edge_features = torch.tensor(local_edge_features, dtype=torch.float)
        #                     else:
        #                         local_edge_features = torch.zeros((0, 2), dtype=torch.float)

        #                     data_graph = Data(
        #                         x=torch.tensor(local_node_features, dtype=torch.float),
        #                         edge_index=local_edge_index,
        #                         edge_attr=local_edge_features
        #                     )
        #                     GNN_action = model.select_action(
        #                         data_graph.x.to(device),
        #                         data_graph.edge_index.to(device),
        #                         data_graph.edge_attr.to(device) if hasattr(data_graph, 'edge_attr') else None,
        #                         epsilon=epsilon
        #                     )

        #                     nodelist[i].list_data_graph.append(copy.deepcopy(data_graph))
        #                     nodelist[i].list_action_obj.append(GNN_action.clone().detach())
        #                     nodelist[i].list_next_data_graph.append(copy.deepcopy(data_graph))
        #                     nodelist[i].gnn_list_len += 1

        #                     action_val = GNN_action.item() if isinstance(GNN_action, torch.Tensor) else GNN_action
        #                     if action_val == 1:
        #                         state = np.zeros(R_state_size)
        #                         state[0:K] = last_data
        #                         state[K:2 * K] = nodelist[i].codememory[0]
        #                         neighbors = getneighborNum(nodelist, neighbor_matrix, i)
        #                         for m in range(len(neighbors)):
        #                             for j in range(R):
        #                                 state[2 * K + m * R * K + j * K: 2 * K + m * R * K + j * K + K] = \
        #                                     nodelist[neighbors[m]].receivememory[j]

        #                         l = nodelist[i].codelen
        #                         L = np.minimum(l, R)
        #                         for t in range(L):
        #                             nodelist[i].list_len += 1
        #                             nodelist[i].list_state.append(copy.deepcopy(state))
        #                             xstate = np.resize(state, [1, R_state_size])
        #                             with torch.no_grad():
        #                                 q = agent_r.get_q_val(xstate)
        #                             action = act_noise(q, action_size, agent_r.epsilon)
        #                             nodelist[i].list_action[t] = action
        #                             next_state = np.zeros(R_state_size)
        #                             if action == 1:
        #                                 r_data = p_xor(r_data, nodelist[i].codememory[t])
        #                             if t < R - 1:
        #                                 next_state[0:K] = r_data
        #                                 next_state[K:2 * K] = nodelist[i].codememory[t + 1]
        #                                 neighbors = getneighborNum(nodelist, neighbor_matrix, i)
        #                                 for m in range(len(neighbors)):
        #                                     for j in range(R):
        #                                         next_state[2 * K + m * R * K + j * K: 2 * K + m * R * K + j * K + K] = \
        #                                             nodelist[neighbors[m]].receivememory[j]

        #                             nodelist[i].list_n_state.append(copy.deepcopy(next_state))
        #                             state = next_state

        #                     l = nodelist[i].codelen
        #                     nodelist[i].codememory[int(l % R)] = last_data
        #                     nodelist[i].codelen = nodelist[i].codelen + 1

        #                     rewards = forward_data(nodelist, links, neighbor_matrix, i, r_data, statistics_edge)
        #                     nodelist[i].list_reward_obj.append(torch.tensor(rewards, dtype=torch.float32).clone().detach())
        #                     for j in range(nodelist[i].list_len):
        #                         nodelist[i].list_rewards[j] = rewards

        #         if receive_sum == 0:
        #             start_send = True
        #             rank = finite_field_rank(nodelist[node_num - 1].datamemory, action_size)
        #             S = rank - rank_des_buffer
        #             new_reward = calculate_reward(K, S, rank)
        #             for i in range(node_num):
        #                 for j in range(nodelist[i].list_len):
        #                     old_reward = nodelist[i].list_rewards[j]
        #                     nodelist[i].list_rewards[j] = old_reward + new_reward
        #             for i in range(node_num):
        #                 if i == 0:
        #                     for j in range(nodelist[i].list_len):
        #                         done = 0
        #                         if j == K - 1:
        #                             done = 1
        #                         agent_s.remember(nodelist[i].list_state[j], nodelist[i].list_action[j],
        #                                          nodelist[i].list_rewards[j],
        #                                          nodelist[i].list_n_state[j], done)
        #                 else:
        #                     for j in range(nodelist[i].list_len):
        #                         done = 0
        #                         if j == K - 1:
        #                             done = 1
        #                         agent_r.remember(nodelist[i].list_state[j], nodelist[i].list_action[j],
        #                                          nodelist[i].list_rewards[j],
        #                                          nodelist[i].list_n_state[j], done)

        #             if rank > max_rank:
        #                 max_rank = rank
        #             for i in range(1, node_num - 1):
        #                 for j in range(nodelist[i].gnn_list_len):
        #                     action = nodelist[i].list_action_obj[j]
        #                     new_reward2 = calculate_reward_GNN(K, S, rank, action)
        #                     nodelist[i].list_reward_obj[j] = new_reward2

        #             rank_des_buffer = rank
        #             edge_statistics_history.append(copy.deepcopy(statistics_edge))
        #             for relay_idx in range(1, node_num - 1):
        #                 for j in range(nodelist[relay_idx].gnn_list_len):
        #                     if relay_idx == node_num - 2 and j == nodelist[relay_idx].gnn_list_len - 1:
        #                         done = 1.0
        #                     else:
        #                         done = 0.0
        #                     model.remember(
        #                         nodelist[relay_idx].list_data_graph[j],
        #                         nodelist[relay_idx].list_action_obj[j],
        #                         nodelist[relay_idx].list_reward_obj[j],
        #                         nodelist[relay_idx].list_next_data_graph[j],
        #                         float(done)
        #                     )
        #                     model.update(device=device)

        #             for key in statistics_edge:
        #                 statistics_edge[key]['loss_count'] = 0
        #                 statistics_edge[key]['rank_increase_count'] = 0

        #             if rank == K:
        #                 break

        # if e > epsilon_period:
        #     epsilon = epsilon_min
        # else:
        #     epsilon = inital_epsilon - float(e) * (inital_epsilon - epsilon_min) / epsilon_period
        # agent_s.epsilon = epsilon
        # agent_r.epsilon = epsilon

        # fz_path = os.path.join(f"{curr_path}/result/", 'code_train.txt')
        # fz = open(fz_path, 'a+')
        # a = ' '
        # print(e, ' ', s_f_num, file=fz)
        # print(a, file=fz)

        fl_path = os.path.join(f"{curr_path}/result/", 'code_test.txt')
        fe_path = os.path.join(f"{curr_path}/result/", 'reward.txt')
        fl = open(fl_path, 'a+')
        fe = open(fe_path, 'a+')
        # ft = open('action.txt','a+')
        # if e % 6 == 0 and e > 0 and model.get_buffer_size() >= model.batch_size:
        if e == 0:

            avg_reward = 0.0
            avg_s_f = 0.0
            avg_overhead = 0

            # 加载保存的最优 epoch 信息
            # with open('best_epoch.pkl', 'rb') as f:
            #     data = pickle.load(f)
            #     best_state = data['best_state']
            # np_random_state, random_state = best_state
            # np.random.set_state(np_random_state)
            # random.setstate(random_state)
            startTime2 = time.time()
            np_random_state = np.random.get_state()
            random_state = random.getstate()
            num_sourse_packet_test = 0
            edge_statistics_history = deque(maxlen=5)
            rank_des_buffer = 0
            max_rank = 0
            
            # 初始化节点编码效率统计
            node_efficiency_stats = {i: NodeEfficiencyStats() for i in range(1, node_num-1)}
            
            for test in range(Max_test):
                total_s_f = 0
                total_reward = 0
                test_nodelist = []
                for i in range(node_num):
                    node = NODE(K, R, i)
                    test_nodelist.append(node)
                    # 清空节点的数据结构
                    node.list_state = []
                    node.list_n_state = []
                    node.list_data_graph = []
                    node.list_action_obj = []
                    node.list_next_data_graph = []
                    node.list_reward_obj = []
                
                for i in range(node_num):
                    statistics_node[i] = {
                        'code_packets': 0,  # 编码包个数
                        'code_rank': 0,  # 编码包的秩
                        # 'is_relay': 1 if (i > 0 and i < node_num - 1) else 0  # 中继节点标志
                    }
                
                # 重置边统计字典
                for key in statistics_edge:
                    statistics_edge[key]['loss_count'] = 0
                    statistics_edge[key]['rank_increase_count'] = 0

                start_send = True
                node_id = 0
                ss_f_num = 0
                des_buffer = []
                des_rank = 0
                s_codelen = 0
                # source_buffer = np.zeros((M, K))
                # source_send_data = []
                data = np.zeros(K)
                edge_loss_count = np.zeros((node_num, node_num), dtype=np.int32)
                edge_rank_increase_count = np.zeros((node_num, node_num), dtype=np.int32)
                while ss_f_num < Max_s_f:
                    # print('node_id',node_id)
                    if start_send:  ### source sends a packet
                        # print('s_send_buffer', source_send_data)
                        for i in range(K):
                            data[i] = 0
                        # print('receive_data', data)
                        test_nodelist[source_id].list_action = np.zeros(K)

                        ss_f_num += 1
                        num_sourse_packet_test += 1
                        k_data = np.zeros(K)
                        pre_data = np.zeros(K)
                        k_data[0] = 1
                        state = np.zeros(S_state_size)
                        state[0:K] = k_data
                        state[K:2 * K] = pre_data
                        neighbors = getneighborNum(test_nodelist, neighbor_matrix, source_id)
                        # print('source_nb', neighbors)
                        for l in range(len(neighbors)):
                            # print('nb_memory', neighbors[l], test_nodelist[neighbors[l]].receivememory)
                            for i in range(R):
                                state[2 * K + l * R * K + i * K:2 * K + l * R * K + i * K + K] = \
                                    test_nodelist[neighbors[l]].receivememory[i]
                        # m_state = preprocess(m_state)
                        # print('source state', state)
                        for t in range(K):  ### single-step decision
                            # print('t',t)
                            xstate = np.resize(state, [1, S_state_size])
                            with torch.no_grad():
                                q = agent_s.get_q_val(xstate)
                            # print('q', q)
                            # print('epsilon',agent_s.epsilon)
                            action = act(q)
                            # if action>1:
                            #     print('state',state)
                            #     print('action',action)
                            #     print('q',q)
                            test_nodelist[source_id].list_action[t] = action
                            next_state = np.zeros(S_state_size)
                            if t < K - 1:
                                k_data = np.zeros(K)
                                k_data[t + 1] = 1
                                pre_data[t] = action
                                next_state[0:K] = k_data
                                next_state[K:2 * K] = pre_data
                                neighbors = getneighborNum(test_nodelist, neighbor_matrix, source_id)
                                for l in range(len(neighbors)):
                                    for i in range(R):
                                        next_state[2 * K + l * R * K + i * K:2 * K + l * R * K + i * K + K] = \
                                            test_nodelist[neighbors[l]].receivememory[i]

                                # for i in range(R):
                                #     next_state[(i+1) * K:(i+1) * K + K] = nodelist[node_id].receivememory[i]
                                # m_next_state = preprocess(m_next_state)

                            # print('s_state', state)
                            # print('s_action', action)
                            # print('next_sate',next_state)
                            test_nodelist[source_id].list_state.append(copy.deepcopy(state))
                            test_nodelist[source_id].list_n_state.append(copy.deepcopy(next_state))
                            state = next_state
                        for j in range(K):
                            data[j] = test_nodelist[source_id].list_action[j]
                        # print('source_send_data', data)
                        rewards = forward_data(test_nodelist, links, neighbor_matrix, source_id,
                                              data, statistics_edge, node_efficiency_stats)  # nodelist, links, neighbor_M, node_id, data
                        # total_reward += rewards
                        # print('rewards', rewards)
                        
                        # 存储reward对象到源节点内部
                        test_nodelist[source_id].list_reward_obj.append(torch.tensor(rewards, dtype=torch.float32).clone().detach())

                        start_send = False
                    else:
                        receive_sum = 0
                        for i in range(node_num - 1):
                            if test_nodelist[i].receive_flag:
                                test_nodelist[i].receive_flag = False
                                while len(test_nodelist[i].packet) > 0:
                                    # print('node receive a packet', i)
                                    # print('packets', test_nodelist[i].packet)
                                    receive_sum += 1
                                    last_data = test_nodelist[i].getpacket()

                                    test_nodelist[i].list_action = np.zeros(K)

                                    r_data = np.zeros(K)
                                    for j in range(K):
                                        r_data[j] = last_data[j]

                                    # 获取当前节点的下一跳节点
                                    next_hop_nodes = np.where(neighbor_matrix[i] == 1)[0]
                                    
                                    # 构建局部节点集合
                                    local_nodes = np.concatenate(([i], next_hop_nodes))
                                    num_local_nodes = len(local_nodes)
                                    
                                 
                                    # 判断L值 - 计算当前拥有的编码包数量
                                    l = test_nodelist[i].codelen
                                    L = np.minimum(l, R)
                                    
                                    # 使用should_use_gnn方法判断是否应该使用GNN
                                    if not node_efficiency_stats[i].should_use_gnn(L):
                                        action = 1
                                        
                                        # 创建一个空的data_graph，以便后续存储
                                        local_node_features = np.zeros((num_local_nodes, 3), dtype=np.float32)
                                        data_graph = Data(
                                            x=torch.tensor(local_node_features, dtype=torch.float),
                                            edge_index=torch.zeros((2, 0), dtype=torch.long),
                                            edge_attr=torch.zeros((0, 2), dtype=torch.float)
                                        )
                                    else:
                                        # 使用GNN
                                        # 直接构建局部节点特征
                                        local_node_features = np.zeros((num_local_nodes, 3), dtype=np.float32)
                                        for idx, node_id in enumerate(local_nodes):
                                            local_node_features[idx, 0] = statistics_node[node_id]['code_packets']
                                            local_node_features[idx, 1] = statistics_node[node_id]['code_rank']
                                        local_node_features[0, 2] = 1.0  # 标记当前决策节点（总是第一个节点）
                                        
                                        # 构建局部边的连接关系
                                        local_edge_index = []
                                        local_edge_features = []
                                        
                                        # 只添加从当前节点到下一跳节点的边
                                        for idx, next_hop in enumerate(next_hop_nodes):
                                            local_edge_index.append([0, idx + 1])  # 当前节点(0)到下一跳节点(idx+1)的边
                                            
                                            # 获取该边的统计信息
                                            loss_count = 0
                                            rank_increase_count = 0
                                            # 从历史记录中提取该边的统计信息
                                            for history in edge_statistics_history:
                                                if (i, next_hop) in history:
                                                    loss_count += history[(i, next_hop)]['loss_count']
                                                    rank_increase_count += history[(i, next_hop)]['rank_increase_count']
                                            
                                            # 加上当前统计
                                            if (i, next_hop) in statistics_edge:
                                                loss_count += statistics_edge[(i, next_hop)]['loss_count']
                                                rank_increase_count += statistics_edge[(i, next_hop)]['rank_increase_count']
                                            
                                            local_edge_features.append([loss_count, rank_increase_count])

                                        # 转换为PyTorch张量格式
                                        local_edge_index = torch.tensor(local_edge_index,
                                                                        dtype=torch.long).t() if local_edge_index else torch.zeros(
                                            (2, 0), dtype=torch.long)
                                        if len(local_edge_features) > 0:
                                            local_edge_features = torch.tensor(local_edge_features, dtype=torch.float)
                                        else:
                                            # 如果没有边特征，创建一个空的特征张量
                                            local_edge_features = torch.zeros((0, 2), dtype=torch.float)
                                        # 创建图数据对象
                                        data_graph = Data(
                                            x=torch.tensor(local_node_features, dtype=torch.float),
                                            edge_index=local_edge_index,
                                            edge_attr=local_edge_features  # 现在一定是tensor而不是None
                                        )

                                        # 使用DQN的select_action方法选择动作
                                        action = model.select_action(
                                            data_graph.x.to(device),
                                            data_graph.edge_index.to(device),
                                            data_graph.edge_attr.to(device) if hasattr(data_graph, 'edge_attr') else None,
                                            epsilon=0.0  # 测试时不使用探索
                                        )

                                    # 存储data_graph和action到节点内部
                                    test_nodelist[i].list_data_graph.append(copy.deepcopy(data_graph))
                                    test_nodelist[i].list_action_obj.append(action if isinstance(action, torch.Tensor) else torch.tensor(action, dtype=torch.float))
                                    
                                    # 记录编码次数，用于更新GNN统计
                                    actual_encoded_count = 0
                                    
                                    if action == 1:
                                        state = np.zeros(R_state_size)
                                        state[0:K] = last_data
                                        state[K:2 * K] = test_nodelist[i].codememory[0]
                                        neighbors = getneighborNum(test_nodelist, neighbor_matrix, i)
                                        for m in range(len(neighbors)):
                                            for j in range(R):
                                                state[2 * K + m * R * K + j * K: 2 * K + m * R * K + j * K + K] = \
                                                    test_nodelist[neighbors[m]].receivememory[j]

                                        l = test_nodelist[i].codelen
                                        L = np.minimum(l, R)
                                        for t in range(L):
                                            test_nodelist[i].list_len += 1
                                            test_nodelist[i].list_state.append(copy.deepcopy(state))
                                            xstate = np.resize(state, [1, R_state_size])
                                            with torch.no_grad():
                                                q = agent_r.get_q_val(xstate)
                                            action = act(q)
                                            actual_encoded_count += 1
                                            test_nodelist[i].list_action[t] = action
                                            next_state = np.zeros(R_state_size)
                                            if action == 1:
                                                r_data = p_xor(r_data, test_nodelist[i].codememory[t])
                                            if t < R - 1:
                                                next_state[0:K] = r_data
                                                next_state[K:2 * K] = test_nodelist[i].codememory[t + 1]
                                                neighbors = getneighborNum(test_nodelist, neighbor_matrix, i)
                                                for m in range(len(neighbors)):
                                                    for j in range(R):
                                                        next_state[2 * K + m * R * K + j * K: 2 * K + m * R * K + j * K + K] = \
                                                            test_nodelist[neighbors[m]].receivememory[j]

                                            test_nodelist[i].list_n_state.append(copy.deepcopy(next_state))
                                            state = next_state
                                            
                                    # 更新GNN决策统计
                                    if i in node_efficiency_stats:
                                        l = test_nodelist[i].codelen
                                        L = np.minimum(l, R)
                                        action_val = action.item() if isinstance(action, torch.Tensor) else action
                                        node_efficiency_stats[i].update_gnn_stats(L, action_val, actual_encoded_count)

                                    l = test_nodelist[i].codelen
                                    test_nodelist[i].codememory[int(l % R)] = last_data
                                    test_nodelist[i].codelen = test_nodelist[i].codelen + 1

                                    rewards = forward_data(test_nodelist, links, neighbor_matrix, i,
                                                        r_data, statistics_edge, node_efficiency_stats)

                                    # 存储reward对象到节点内部
                                    test_nodelist[i].list_reward_obj.append(torch.tensor(rewards, dtype=torch.float32).clone().detach())

                        if receive_sum == 0:
                            start_send = True
                            rank = finite_field_rank(test_nodelist[node_num - 1].datamemory, action_size)
                            S = rank - rank_des_buffer
                            new_reward2 = calculate_reward(K, S, rank)
                            rank_des_buffer = rank
                            # new_reward2 = improved_reward(K, parallel_path, S, max_rank)
                            if rank > max_rank:
                                max_rank = rank

                            for i in range(1, node_num - 1):
                                for j in range(test_nodelist[i].gnn_list_len):
                                    old_reward = test_nodelist[i].list_reward_obj[j]
                                    action = test_nodelist[i].list_action_obj[j]
                                    new_reward2 = calculate_reward_GNN(K, S, rank, action) + old_reward
                                    test_nodelist[i].list_reward_obj[j] = new_reward2
                                    # total_reward += new_reward2
                            rank_des_buffer = rank

                            # print('receive_memory',test_nodelist[node_num - 1].datamemory)
                            edge_statistics_history.append(copy.deepcopy(statistics_edge))

                            if rank == K:
                                total_reward = total_reward / ss_f_num
                                break

                # print('des_rank', des_rank)
                # print('s_f', ss_f_num, 'total_reward', total_reward)
                avg_reward += total_reward
                source_send_count_list.append(ss_f_num)
                avg_s_f += ss_f_num
                overhead = (1 / K) * (len(test_nodelist[node_num - 1].datamemory) - K) * 100
                avg_overhead += overhead
                e_time2 = time.time()
                during_time2 = e_time2 - startTime2
                average_time2 = during_time2 / (test + 1)
                remaining_time2 = average_time2 * (Max_test - (test + 1))
                print("\r test: %d, remaining: %d s" % (test, remaining_time2), end="")
            # print('total_reward',total_reward)
            # print('avg_reward',avg_reward)
            avg_s_f = avg_s_f / Max_test
            avg_reward = avg_reward / Max_test
            # print('e', e, 'avg_s_f_num', avg_s_f, 'avg_reward', avg_reward)
            avg_overhead = avg_overhead / Max_test
            # print('avg_overhead', avg_overhead)
            a = ' '
            avg_s_test = avg_s_f
            print(e, ' ', avg_s_f, file=fl)
            print(a, file=fl)
            # print(a, file=fl)
            print(e, ' ', avg_reward, file=fe)
            print(a, file=fe)
            # writer1.add_scalar('rewards', avg_reward, e)
            # writer1.add_scalar('packets', avg_s_f, e)
            # if avg_s_f == K:
            # print('avg_s_f',avg_s_f)
            # print('min_f',min_f)
            if avg_s_f < min_f:
                # print('save_model')
                min_f = avg_s_f
                # print('min_f',min_f)
                # os.makedirs(f"{curr_path}/model/{curr_time}/{e}/", exist_ok=True)
                # fs_path = os.path.join(f"{curr_path}/model/{curr_time}/{e}/", 'dqn_agent_s_min.pt')
                # fr_path = os.path.join(f"{curr_path}/model/{curr_time}/{e}/", 'dqn_agent_r_min.pt')
                # gnn_path = os.path.join(f"{curr_path}/model/{curr_time}/{e}/", 'gnn_model_dqn.pt')
                # agent_s.save_network(path=fs_path)
                # agent_r.save_network(path=fr_path)
                # model.save_network(path=gnn_path)
                # best_state = (np_random_state, random_state)
                # with open('best_epoch_GNN.pkl', 'wb') as f:
                #     pickle.dump({
                #         'best_state': best_state,
                #     }, f)
            
        e_time = time.time()
        during_time = e_time - startTime
        average_time = during_time / (e + 1)
        remaining_time = average_time * (EPISODES - (e + 1))
        if e % 10 == 0:
            print("\r episode: %d, remaining: %d s" % (e, remaining_time), end="")

        data_processor.write_counts_to_csv(source_send_count_list, 'Packet_log', 'counts.csv')
        decode_probability = data_processor.calculate_decode_probability(source_send_count_list)
        data_processor.write_results_to_csv('General-10-15-AttenNC', decode_probability, avg_overhead,
                                            data_processor.std_dev(source_send_count_list), min_f, 'data_AttenNC')