import torch
from torch_geometric.data import Data

K_n = {
    20: 2,
    50: 3,
    100: 4
}

EPS = 1e-10

def build_edge_index_map(edge_index, n_nodes, device):
    edge_to_idx_tensor = torch.full((n_nodes, n_nodes), -1, dtype=torch.long, device=device)
    for i, (u, v) in enumerate(edge_index.t()):
        edge_to_idx_tensor[u.item(), v.item()] = i
        if u != v:
            edge_to_idx_tensor[v.item(), u.item()] = i
    return edge_to_idx_tensor

def encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, device):
    if not all_solutions:
        return torch.zeros(n_edges, device=device)
    costs = torch.tensor([sol[1].item() for sol in all_solutions], device=device)
    sorted_indices = torch.argsort(costs)
    top_k = max(1, len(all_solutions) // 4)
    top_indices = sorted_indices[:top_k]
    top_paths = [all_solutions[i][0] for i in top_indices.cpu().numpy()]
    top_costs = costs[top_indices]
    weights = 1.0 / (top_costs + EPS)
    weights = weights / weights.sum()
    max_path_len = max(len(path) for path in top_paths)
    padded_paths = []
    for path in top_paths:
        pad_len = max_path_len - len(path)
        padded_path = torch.cat([path, torch.full((pad_len,), -1, device=device, dtype=torch.long)])
        padded_paths.append(padded_path)
    padded_paths = torch.stack(padded_paths)
    u = padded_paths[:, :-1]
    v = padded_paths[:, 1:]
    valid_mask = (u != -1) & (v != -1) &  (u < edge_to_idx_tensor.size(0)) &  (v < edge_to_idx_tensor.size(0)) & (u != v)  # 排除自环

    u_valid = u[valid_mask]
    v_valid = v[valid_mask]
    edge_indices = edge_to_idx_tensor[u_valid, v_valid]
    valid_edge_mask = (edge_indices >= 0) & (edge_indices < n_edges)
    valid_indices = edge_indices[valid_edge_mask]
    sol_valid_counts = valid_mask.sum(dim=1)
    weight_indices = torch.repeat_interleave(
        torch.arange(top_k, device=device),
        sol_valid_counts
    )
    valid_weights = weights[weight_indices][valid_edge_mask]
    dynamic_feat = torch.zeros(n_edges, device=device)
    if valid_indices.numel() > 0:
        dynamic_feat.scatter_add_(0, valid_indices, valid_weights)
    max_val = dynamic_feat.max()
    return dynamic_feat / (max_val + EPS) if max_val > EPS else dynamic_feat

def gen_prizes(n, device):
    prizes = torch.rand(size=(n,), device=device)
    return torch.cat((torch.tensor([0.], device=device), prizes))

def gen_penalties(n, device):
    K = K_n[n]
    beta = torch.rand(size=(n,), device=device) * 3 * K / n
    return torch.cat((torch.tensor([0.], device=device), beta))

def gen_distance_matrix(coordinates):
    n_nodes = len(coordinates)
    distances = torch.norm(coordinates[:, None] - coordinates, dim=2, p=2)
    return distances

def gen_inst(n, device):
    coor = torch.rand((n+1, 2), device=device)
    dist_mat = gen_distance_matrix(coor)
    prizes = gen_prizes(n, device)
    penalties = gen_penalties(n, device)
    return dist_mat, prizes, penalties

def gen_pyg_data(prizes, penalties, dist_mat):
    n_nodes = prizes.size(0)
    x = torch.stack((prizes, penalties)).permute(1, 0) # (n+1, 2)
    nodes = torch.arange(n_nodes, device=prizes.device) # (n+1,)
    v = nodes.repeat(n_nodes)
    u = torch.repeat_interleave(nodes, n_nodes)
    edge_index = torch.stack([u, v]) # (2, n+1)
    edge_attr = dist_mat.reshape(-1,)
    pyg_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr.unsqueeze(-1))
    return pyg_data

def load_test_dataset(n_node, device):
    test_list = []
    dataset = torch.load(f'../data/pctsp/testDataset-{n_node}.pt', map_location=device)
    for inst in dataset:
        dist_mat, prizes, penalties = inst[:-2], inst[-2], inst[-1]
        test_list.append((dist_mat, prizes, penalties))
    return test_list

if __name__ == "__main__":
    torch.manual_seed(123456)
    import pathlib
    pathlib.Path('../data/pctsp').mkdir(parents=False, exist_ok=True) 
    for n in [20, 50, 100]:
        testDataset = []
        for _ in range(100):
            dist_mat, prizes, penalties = gen_inst(n, 'cpu')
            testDataset.append(torch.cat([dist_mat, prizes.unsqueeze(0), penalties.unsqueeze(0)], dim=0))
        torch.save(torch.stack(testDataset), f"../data/pctsp/testDataset-{n}.pt")