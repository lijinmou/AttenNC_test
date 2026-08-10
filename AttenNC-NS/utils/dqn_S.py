import random
import math
import numpy as np
import torchada
import torch
import torch.nn as nn
from collections import deque
from pathlib import Path
import torch.nn.functional as F
# from utils.ReplayBuffer import PrioritizedReplayBuffer
from utils.ReplayBuffer import ReplayBuffer
from utils.source_agent_pytorch import Network_S
from typing import *
import os
UPDATE_TARGET_STEPS = 100
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 200
LR = 0.0001
t = 0.95

class DQNAgent_S(nn.Module):
    def __init__(self, state_size, arg_dict, device):
        super(DQNAgent_S, self).__init__()
        self.batch_size = 32
        self.state_size = state_size
        self.arg_dict = arg_dict
        self.device = device
        self.memory_size = 10000
        self.alpha = 0.6
        self.beta = 0.4
        self.prior_eps = 1e-6
        # self.memory = PrioritizedReplayBuffer(self.state_size, self.memory_size, self.batch_size,
        #                                       self.alpha)
        self.memory = ReplayBuffer(self.state_size, self.memory_size, self.batch_size,)
        self.gamma = 0.99  # discount rate
        self.train_step = 0
        self.train_start = 0
        self.learning_rate = 0.0001
        self.K = arg_dict['K']
        self.R = arg_dict['R']
        self.parallel_path = arg_dict['parallel_path']
        # create network
        self.dqn = self.create_q_network().to(device)
        self.target_net = self.create_q_network().to(device)
        self.target_net.load_state_dict(self.dqn.state_dict())

        self.target_net.eval()
        # self.dqn.reset_noise()
        # self.target_net.reset_noise()

        self.optimizer = torch.optim.Adam(self.dqn.parameters(), lr=self.learning_rate)
        self.is_test = False

        # initialization
        # self.load_network()
        self.transition = list()
        self.epsilon = 1

    def create_q_network(self):
        return Network_S(self.state_size, self.arg_dict, self.device).to(self.device)

    def _compute_dqn_loss(self, samples: Dict[str, np.ndarray]) -> torch.Tensor:
        """Return utils loss."""
        state = torch.FloatTensor(samples["obs"]).to(self.device)
        next_state = torch.FloatTensor(samples["next_obs"]).to(self.device)
        action = torch.LongTensor(samples["acts"].reshape(-1, 1)).to(self.device)
        reward = torch.FloatTensor(samples["rews"].reshape(-1, 1)).to(self.device)
        done = torch.FloatTensor(samples["done"].reshape(-1, 1)).to(self.device)
        # q_value_batch = self.policy_net(state_batch).gather(dim=1, index=action_batch)  # 实际的Q值
        # next_q_value_batch = self.policy_net(next_state_batch)  # 下一个状态对应的实际策略网络Q值
        # next_target_value_batch = self.target_net(next_state_batch)  # 下一个状态对应的目标网络Q值
        # # 将策略网络Q值最大的动作对应的目标网络Q值作为期望的Q值
        # next_target_q_value_batch = next_target_value_batch.gather(1, torch.max(next_q_value_batch, 1)[1].unsqueeze(1))
        # expected_q_value_batch = reward_batch + self.gamma * next_target_q_value_batch * (1 - done_batch)  # 期望的Q值
        # 计算损失
        # G_t   = r + gamma * v(s_{t+1})  if state != Terminal
        #       = r                       otherwise
        curr_q_value = self.dqn(state).gather(1, action)
        # print("curr_q_value", torch.max(curr_q_value))
        next_q_value = self.target_net(
            next_state
        ).max(dim=1, keepdim=True)[0].detach()
        mask = 1 - done
        target = (reward + self.gamma * next_q_value * mask)

        # calculate element-wise utils loss
        elementwise_loss = F.smooth_l1_loss(curr_q_value, target, reduction="none")
        return elementwise_loss

    def update_model(self) -> torch.Tensor:
        """Update the model by gradient descent."""
        # PER needs beta to calculate weights
        # samples = self.memory.sample_batch(self.beta)
        samples = self.memory.sample_batch()
        # weights = torch.FloatTensor(
        #     samples["weights"].reshape(-1, 1)
        # ).to(self.device)
        # indices = samples["indices"]

        # PER: importance sampling before average
        elementwise_loss = self._compute_dqn_loss(samples)
        # loss = torch.mean(elementwise_loss * weights)
        loss = torch.mean(elementwise_loss)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # PER: update priorities
        # loss_for_prior = elementwise_loss.detach().cpu().numpy()
        # new_priorities = loss_for_prior + self.prior_eps
        # self.memory.update_priorities(indices, new_priorities)

        # self.dqn.reset_noise()
        # self.target_net.reset_noise()
        self.train_step = self.train_step + 1
        return self.train_step

    # remember 将当前时刻的数据存储下来
    def remember(self, state, action, reward, next_state, done):
        self.transition = [state, action, reward, next_state, done]
        self.memory.store(*self.transition)
        if len(self.memory) > self.batch_size:
            self.update_model()

            if self.train_step % UPDATE_TARGET_STEPS == 0:
                self.update_target_soft()

    def update_target_soft(self):
        if self.train_step % UPDATE_TARGET_STEPS == 0:
            for target_param, source_param in zip(self.target_net.parameters(),
                                                  self.dqn.parameters()):
                target_param.data.copy_(
                    (1 - t) * target_param.data + t * source_param.data)

    # get_q_val 获取状态对应的q值
    def get_q_val(self, state_batch):
        q_val = self.dqn(torch.FloatTensor(state_batch).to(self.device)).detach().cpu().numpy()
        return q_val

    def load_network(self, path):
        # 加载文件内容
        loaded = torch.load(path, map_location=self.device)

        # 判断文件内容类型
        if isinstance(loaded, dict):
            # 如果加载的是 state_dict，直接加载到模型
            self.dqn.load_state_dict(loaded)
        else:
            # 如果加载的是完整模型对象，提取其 state_dict
            self.dqn.load_state_dict(loaded.state_dict())

        # 同步目标网络参数
        self.target_net.load_state_dict(self.dqn.state_dict())

    def save_network(self, path):
        # 创建父目录（自动处理多级目录创建）
        os.makedirs(os.path.dirname(path), exist_ok=True)

        try:
            torch.save(self.dqn.state_dict(), path)
            print(f"成功保存模型到：{path}")
        except Exception as e:
            print(f"保存失败！错误信息：{str(e)}")
