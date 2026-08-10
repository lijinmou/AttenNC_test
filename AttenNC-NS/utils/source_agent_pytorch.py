import torchada
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time

# Modified Network_S with shared path MLP for dynamic parallel_path
class Network_S(nn.Module):
    def __init__(self, state_dim, arg_dict, device):
        super(Network_S, self).__init__()
        self.action_dim = arg_dict['action_size']
        self.K = arg_dict['K']
        self.R = arg_dict['R']
        self.device = device
        self.parallel_path = arg_dict['parallel_path']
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

        # Final merge MLP
        merge_in = num_test * 2  # self_out + aggregated path_out
        self.merge_fc1 = nn.Linear(merge_in, num_units)
        self.merge_fc2 = nn.Linear(num_units, num_units)
        self.merge_fc3 = nn.Linear(num_units, self.action_dim)

    def forward(self, x):
        # x: [B, (R*parallel_path + 2), K]
        # print(x)
        x = x.reshape(-1, self.R * self.parallel_path + 2, self.K)
        B = x.size(0)
        self_part = x[:, :2, :].reshape(B, -1)         # [B, 2*K]
        path_part = x[:, 2:, :]                        # [B, R*parallel_path, K]

        # --- Self MLP ---
        h1 = F.relu(self.self_fc1(self_part))          # [B, num_units]
        self_out = F.relu(self.self_fc2(h1))           # [B, num_test]

        # --- Path segments MLP (shared MLPs) ---
        path_outs = []
        path_segments = path_part.size(1) // self.R    # dynamic parallel_path count
        for i in range(path_segments):
            seg = path_part[:, i*self.R:(i+1)*self.R, :].reshape(B, -1)  # [B, R*K]
            h_seg = F.relu(self.shared_path_fc1(seg))                   # [B, num_units]
            seg_out = F.relu(self.shared_path_fc2(h_seg))               # [B, num_test]
            path_outs.append(seg_out)
        stack = torch.stack(path_outs, dim=2)          # [B, num_test, parallel_path]

        # attention of self_out over path_outs
        attn = F.softmax(torch.matmul(self_out.unsqueeze(1), stack) / math.sqrt(self.num_test), dim=2)
        path_agg = torch.matmul(attn, stack.transpose(1,2)).squeeze(1)  # [B, num_test]
        path_agg = F.relu(self.path_norm(path_agg))

        # --- Merge ---
        merged = torch.cat([self_out, path_agg], dim=1)  # [B, num_test*2]
        h = F.relu(self.merge_fc1(merged))               # [B, num_units]
        h = F.relu(self.merge_fc2(h))                    # [B, num_units]
        out = self.merge_fc3(h)                          # [B, action_dim]
        return out

# ======= Test =======
if __name__ == "__main__":
    arg_dict = {
        'action_size': 2,
        'K': 5,
        'R': 3,
        'fc1_out_features': 256,

    }
    R = arg_dict['R']
    K = arg_dict['K']

    # test with dynamic parallel_path
    for parallel_path in [1, 2, 3]:
        arg_dict['parallel_path'] = parallel_path
        print(f"\n=== Testing with parallel_path = {parallel_path} ===")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Network_S(state_dim=None, arg_dict=arg_dict, device=device).to(device)
        test_input = torch.randint(0, 2, (1, R * parallel_path + 2, K)).float().to(device)
        print("Input shape:", test_input.shape)
        with torch.no_grad():
            start = time.time()
            out = model(test_input)
            end = time.time()
        print("Output shape:", out.shape)
        print(f"Forward time: {end-start:.6f}s")
