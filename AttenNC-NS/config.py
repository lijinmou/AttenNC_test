# config.py
import torch
EPISODES = 1
Max_test = 1000
K = 10
M = 9
R = 8
device = torch.device('cuda:7' if torch.musa.is_available() else 'cpu')
batch_size = 32
extrinsic_reward = 1
epsilon = 1
fc1_features = 512
fc1_path_features = 512
max_buffer_size = 10000
epsilon_period = 3000

learning_rate = 0.0001
gamma = 0.99
hidden_dim = 64

epsilon_min = 0.01

action_size = 2
Max_s_f = 50
inital_epsilon = 1
restart_max = 30