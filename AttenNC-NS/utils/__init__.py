# 从utils包导出GNN和PPO相关模块
from .gnn_model import GNNMARL

# 导出DQN相关模块 
from .dqn_S import DQNAgent_S
from .dqn_R import DQNAgent_R

# utils包版本号
__version__ = '1.0.0' 