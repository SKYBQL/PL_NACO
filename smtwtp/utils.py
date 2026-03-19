import torch
from torch_geometric.data import Data
import pickle

EPS=1e-10

def build_edge_index_map(edge_index, n_nodes, device):
    edge_to_idx_tensor = torch.full((n_nodes, n_nodes), -1, dtype=torch.long, device=device)
    for i, (u, v) in enumerate(edge_index.t()):
        u = u.item()
        v = v.item()
        edge_to_idx_tensor[u, v] = i
    return edge_to_idx_tensor

def encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, device):
    if not all_solutions:
        return torch.zeros(n_edges, device=device)
    objs = torch.tensor([sol[1].item() for sol in all_solutions], device=device, dtype=torch.float)
    sorted_indices = torch.argsort(objs, descending=False)
    top_k = max(1, len(all_solutions) // 4)
    top_indices = sorted_indices[:top_k]
    top_paths = [all_solutions[i][0] for i in top_indices.cpu().numpy()]
    top_objs = objs[top_indices]
    inv_top_objs = 1.0 / (top_objs + EPS)
    weights = inv_top_objs / (inv_top_objs.sum() + EPS)
    max_path_len = max(len(path) for path in top_paths)
    padded_paths = []
    for path in top_paths:
        pad_len = max_path_len - len(path)
        padded_path = torch.cat([path, torch.full((pad_len,), -1, device=device, dtype=torch.long)])
        padded_paths.append(padded_path)
    padded_paths = torch.stack(padded_paths)
    u = padded_paths[:, :-1]
    v = padded_paths[:, 1:]
    dummy_node_idx = edge_to_idx_tensor.shape[0] - 1
    valid_mask = (u != -1) & (v != -1) & (u != dummy_node_idx) & (v != dummy_node_idx)
    u_flat = u[valid_mask]
    v_flat = v[valid_mask]
    edge_indices = edge_to_idx_tensor[u_flat, v_flat]
    edge_valid_mask = (edge_indices >= 0) & (edge_indices < n_edges)
    valid_edge_indices = edge_indices[edge_valid_mask]
    dynamic_feat = torch.zeros(n_edges, device=device)
    if valid_edge_indices.numel() == 0:
        return dynamic_feat
    sol_valid_counts = valid_mask.sum(dim=1)
    weight_indices = torch.repeat_interleave(torch.arange(top_k, device=device), sol_valid_counts)
    weight_indices = weight_indices[edge_valid_mask]
    valid_weights = weights[weight_indices]
    dynamic_feat.scatter_add_(
        dim=0,
        index=valid_edge_indices,
        src=valid_weights
    )
    max_val = dynamic_feat.max()
    if max_val > EPS:
        dynamic_feat = dynamic_feat / max_val
    return dynamic_feat

def instance_gen(n, device):
    due_time_norm = torch.rand(size=(n,), device=device)  # [n,]
    due_time = due_time_norm * (n)
    weights = torch.rand(size=(n,), device=device)  # [n,]
    processing_time = torch.rand(size=(n,), device=device) # [n]
    
    x = torch.stack([due_time_norm, weights]).T # (n, 2)
    x_depot = torch.zeros(size=(1, 2), device=device)
    x = torch.cat([x_depot, x], dim=0)
    
    _edge_attr = torch.cat([torch.zeros(size=(1,), device=device), processing_time]) # (n+1,) 
    edge_attr = torch.repeat_interleave(_edge_attr, n+1).unsqueeze(-1)
    nodes = torch.arange(n+1, device=device)
    u = nodes.repeat(n+1)
    v = torch.repeat_interleave(nodes, n+1)
    edge_index = torch.stack([u,v])
    pyg_data = Data(x=x, edge_attr=edge_attr, edge_index=edge_index)
    return pyg_data, due_time, weights, processing_time

def load_test_dataset(n_node, device):
    with open(f"../data/smtwtp/test{n_node}.pkl", "rb") as f:
        loaded_list = pickle.load(f)
    for i in range(len(loaded_list)):
        for j in range(len(loaded_list[0])):
            loaded_list[i][j] = loaded_list[i][j].to(device)
    return loaded_list

if __name__ == '__main__':
    torch.manual_seed(123456)
    import pathlib
    pathlib.Path('../data/smtwtp').mkdir(parents=False, exist_ok=True) 
    problem_sizes = [20]
    dataset_size = 100
    for p_size in problem_sizes:
        dataset = []
        for _ in range(dataset_size):        
            pyg_data, due_time, weights, processing_time = instance_gen(p_size, 'cpu')
            dataset.append([pyg_data, due_time, weights, processing_time])
        with open(f"../data/smtwtp/test{p_size}.pkl", "wb") as f:
            pickle.dump(dataset, f)