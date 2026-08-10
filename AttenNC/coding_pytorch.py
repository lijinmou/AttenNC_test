import random
import numpy as np
# import torchada
import torch
import time
import datetime
import copy  # 添加copy模块用于深拷贝
torch.backends.cudnn.enabled = False
np.set_printoptions(threshold=np.inf)
from utils.dqn_S import *
from utils.dqn_R import *
from node import *
import pickle
import argparse
# import matplotlib.pyplot as plt
import os
import math
# from tensorboardX import SummaryWriter
from config_parser import load_config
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


def forward_data(nodelist, links, neighbor_M, node_id, data):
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

    for i in range(node_id + 1, len(neighbor_M)):
        if neighbor_M[node_id][i] == 1:
            rand = np.random.rand()
            # print('rand',rand)
            if rand > links[node_id][i]:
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
                if rank2 > rank1:
                    reward = extrinsic_reward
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


if __name__ == "__main__":

    startTime = time.time()
    curr_time = datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    curr_path = os.path.dirname(os.path.abspath(__file__))
    config = load_config()
    node_num = config['node_num']
    neighbor_matrix = config['neighbor_matrix']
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

    agent_s = DQNAgent_S(S_state_size, config, device)
    agent_r = DQNAgent_R(R_state_size, config, device)
    agent_s = torch.compile(agent_s)
    agent_r = torch.compile(agent_r)
    os.makedirs(f"{curr_path}/result/", exist_ok=True)
    agent_r.load_network("./models/dqn_agent_r_min.pt")
    agent_s.load_network("./models/dqn_agent_s_min.pt")
    avg_s_test = 0
    min_f = Max_s_f
    num_sourse_packet = 0
    for e in range(EPISODES):
        # nodelist = []
        # for i in range(node_num):
        #     node = NODE(K, R, i)
        #     nodelist.append(node)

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

        # while s_f_num < Max_s_f:
        #     if start_send:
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
        #         rewards = forward_data(nodelist, links, neighbor_matrix, source_id, data)
        #         for j in range(nodelist[source_id].list_len):
        #             nodelist[source_id].list_rewards[j] = rewards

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

        #                     # 中继 agent 直接为缓存中的每个包选择编码系数，不再进行节点选择。
        #                     state = np.zeros(R_state_size)
        #                     state[0:K] = last_data
        #                     state[K:2 * K] = nodelist[i].codememory[0]
        #                     neighbors = getneighborNum(nodelist, neighbor_matrix, i)
        #                     for m in range(len(neighbors)):
        #                         for j in range(R):
        #                             state[2 * K + m * R * K + j * K: 2 * K + m * R * K + j * K + K] = \
        #                                 nodelist[neighbors[m]].receivememory[j]

        #                     l = nodelist[i].codelen
        #                     L = np.minimum(l, R)
        #                     for t in range(L):
        #                         nodelist[i].list_len += 1
        #                         nodelist[i].list_state.append(copy.deepcopy(state))
        #                         xstate = np.resize(state, [1, R_state_size])
        #                         with torch.no_grad():
        #                             q = agent_r.get_q_val(xstate)
        #                         action = act_noise(q, action_size, agent_r.epsilon)
        #                         nodelist[i].list_action[t] = action
        #                         next_state = np.zeros(R_state_size)
        #                         if action == 1:
        #                             r_data = p_xor(r_data, nodelist[i].codememory[t])
        #                         if t < R - 1:
        #                             next_state[0:K] = r_data
        #                             next_state[K:2 * K] = nodelist[i].codememory[t + 1]
        #                             neighbors = getneighborNum(nodelist, neighbor_matrix, i)
        #                             for m in range(len(neighbors)):
        #                                 for j in range(R):
        #                                     next_state[2 * K + m * R * K + j * K: 2 * K + m * R * K + j * K + K] = \
        #                                         nodelist[neighbors[m]].receivememory[j]

        #                         nodelist[i].list_n_state.append(copy.deepcopy(next_state))
        #                         state = next_state

        #                     l = nodelist[i].codelen
        #                     nodelist[i].codememory[int(l % R)] = last_data
        #                     nodelist[i].codelen = nodelist[i].codelen + 1

        #                     rewards = forward_data(nodelist, links, neighbor_matrix, i, r_data)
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
        #             rank_des_buffer = rank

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
        # 两个系数选择 agent 都获得足够经验后执行测试。
        # if (e % 6 == 0 and e > 0
        #         and len(agent_s.memory) >= agent_s.batch_size
        #         and len(agent_r.memory) >= agent_r.batch_size):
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
            rank_des_buffer = 0
            max_rank = 0

            for test in range(Max_test):
                total_s_f = 0
                total_reward = 0
                test_nodelist = []
                for i in range(node_num):
                    node = NODE(K, R, i)
                    test_nodelist.append(node)

                start_send = True
                node_id = 0
                ss_f_num = 0
                des_buffer = []
                des_rank = 0
                s_codelen = 0
                # source_buffer = np.zeros((M, K))
                # source_send_data = []
                data = np.zeros(K)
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
                        rewards = forward_data(test_nodelist, links, neighbor_matrix, source_id, data)
                        # total_reward += rewards
                        # print('rewards', rewards)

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

                                    # 中继 agent 直接为缓存中的每个包选择编码系数。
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

                                    l = test_nodelist[i].codelen
                                    test_nodelist[i].codememory[int(l % R)] = last_data
                                    test_nodelist[i].codelen = test_nodelist[i].codelen + 1

                                    rewards = forward_data(test_nodelist, links, neighbor_matrix, i, r_data)

                        if receive_sum == 0:
                            start_send = True
                            rank = finite_field_rank(test_nodelist[node_num - 1].datamemory, action_size)
                            S = rank - rank_des_buffer
                            new_reward2 = calculate_reward(K, S, rank)
                            rank_des_buffer = rank
                            # new_reward2 = improved_reward(K, parallel_path, S, max_rank)
                            if rank > max_rank:
                                max_rank = rank

                            if rank == K:
                                total_reward = total_reward / ss_f_num
                                break

                # print('des_rank', des_rank)
                # print('s_f', ss_f_num, 'total_reward', total_reward)
                avg_reward += total_reward
                avg_s_f += ss_f_num
                overhead = (1 / K) * (len(test_nodelist[node_num - 1].datamemory) - K) * 100
                avg_overhead += overhead
                e_time2 = time.time()
                during_time2 = e_time2 - startTime2
                average_time2 = during_time2 / (test + 1)
                remaining_time2 = average_time2 * (Max_test - (test + 1))
                # print("\r test: %d, remaining: %d s" % (test, remaining_time2), end="")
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
                # agent_s.save_network(path=fs_path)
                # agent_r.save_network(path=fr_path)
                # best_state = (np_random_state, random_state)
                # with open('best_epoch.pkl', 'wb') as f:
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
        data_processor.write_results_to_csv('General-10-6-AttenNC', decode_probability, avg_overhead,
                                            data_processor.std_dev(source_send_count_list), min_f, 'data_AttenNC')