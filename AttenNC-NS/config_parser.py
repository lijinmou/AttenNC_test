# config_parser.py  
import config
import config_topology
def load_config():
    return {
        'EPISODES': config.EPISODES,
        'Max_test': config.Max_test,
        'K': config.K,
        'M': config.M,
        'R': config.R,
        'device': config.device,
        'batch_size': config.batch_size,
        'extrinsic_reward': config.extrinsic_reward,
        'epsilon': config.epsilon,
        'epsilon_min': config.epsilon_min,
        'epsilon_period': config.epsilon_period,
        'parallel_path': config_topology.parallel_path,
        'max_nb': config_topology.max_nb,
        'fc1_features': config.fc1_features,
        'fc1_path_features': config.fc1_path_features,
        'action_size': config.action_size,
        'max_buffer_size': config.max_buffer_size,
        'learning_rate': config.learning_rate,
        'gamma': config.gamma,
        'hidden_dim': config.hidden_dim,

        'Max_s_f': config.Max_s_f,
        'inital_epsilon': config.inital_epsilon,
        'restart_max': config.restart_max,
        'node_num': config_topology.node_num,
        'neighbor_matrix': config_topology.neighbor_matrix,
        'links': config_topology.links,

    }