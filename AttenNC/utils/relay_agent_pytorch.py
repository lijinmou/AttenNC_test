import torchada
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Network_R(nn.Module):
    def __init__(self, state_dim, arg_dict, device):
        super(Network_R, self).__init__()
        self.action_dim = arg_dict['action_size']
        self.K = arg_dict['K']
        self.R = arg_dict['R']
        self.device = device
        self.parallel_path = arg_dict['max_nb']

        # MLP sizes
        num_units = arg_dict['fc1_features']
        num_path_units = arg_dict['fc1_path_features']
        num_test = num_units // 2
        self.num_test = num_test

        # Self MLP: operate on the first 2 rows (sliced_x)
        self.self_fc1 = nn.Linear(2 * self.K, num_units)
        self.self_fc2 = nn.Linear(num_units, num_test)

        # Shared path MLP (to support dynamic parallel_path)
        in_feat = self.R * self.K
        self.shared_path_fc1 = nn.Linear(in_feat, num_path_units)
        self.shared_path_fc2 = nn.Linear(num_path_units, num_test)
        self.path_norm = nn.LayerNorm(num_test)

        # Merge
        merge_in = num_test * 2
        self.merge_fc1 = nn.Linear(merge_in, num_units)
        self.merge_fc2 = nn.Linear(num_units, num_units)
        self.merge_fc3 = nn.Linear(num_units, self.action_dim)

    def forward(self, x):
        # x: [B, R*nb + 2, K]
        x = x.reshape(-1, self.R * self.parallel_path + 2, self.K)
        B = x.size(0)
        x = x.view(B, -1, self.K)

        self_part = x[:, :2, :].reshape(B, -1)   # [B, 2*K]
        path_part = x[:, 2:, :]                  # [B, R*nb, K]
        nb = path_part.size(1) // self.R         # dynamically infer nb

        # Self part
        h1 = F.relu(self.self_fc1(self_part))     # [B, num_units]
        self_out = F.relu(self.self_fc2(h1))      # [B, num_test]

        # Path part
        path_outs = []
        for i in range(nb):
            seg = path_part[:, i*self.R:(i+1)*self.R, :].reshape(B, -1)  # [B, R*K]
            h_seg = F.relu(self.shared_path_fc1(seg))                    # [B, num_units]
            seg_out = F.relu(self.shared_path_fc2(h_seg))                # [B, num_test]
            path_outs.append(seg_out)
        stack = torch.stack(path_outs, dim=2)      # [B, num_test, nb]

        # Attention
        attn = F.softmax(torch.matmul(self_out.unsqueeze(1), stack) / math.sqrt(self.num_test), dim=2)
        path_agg = torch.matmul(attn, stack.transpose(1, 2)).squeeze(1)  # [B, num_test]
        path_agg = F.relu(self.path_norm(path_agg))

        # Merge
        merged = torch.cat([self_out, path_agg], dim=1)  # [B, 2*num_test]
        h = F.relu(self.merge_fc1(merged))
        h = F.relu(self.merge_fc2(h))
        out = self.merge_fc3(h)
        return out

if __name__ == "__main__":
    arg_dict = {
        'action_size': 2,
        'K': 5,
        'R': 3,
        'fc1_out_features': 256,
    }
    R = arg_dict['R']
    K = arg_dict['K']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



    for nb in [1, 2, 3]:  # test with increasing number of parallel paths
        arg_dict['max_nb'] = nb
        print(f"\n=== Testing with nb = {nb} ===")
        model = Network_R(state_dim=None, arg_dict=arg_dict, device=device).to(device)
        test_input = torch.randint(0, 2, (1, R * nb + 2, K)).float().to(device)
        print("Input shape:", test_input.shape)
        with torch.no_grad():
            out = model(test_input)
        print("Output shape:", out.shape)
