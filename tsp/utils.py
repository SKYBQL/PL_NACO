import torch
from torch_geometric.data import Data
EPS=1e-10


def build_edge_index_map(edge_index, n_nodes, device):
    edge_to_idx_tensor = torch.full((n_nodes, n_nodes), -1, dtype=torch.long, device=device)
    for i, (u, v) in enumerate(edge_index.t()):
        edge_to_idx_tensor[u.item(), v.item()] = i
        edge_to_idx_tensor[v.item(), u.item()] = i
    return edge_to_idx_tensor


def encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, device):
    if not all_solutions:
        return torch.zeros(n_edges, device=device)
    objs = torch.tensor([sol[1].item() for sol in all_solutions], device=device, dtype=torch.float)
    sorted_indices = torch.argsort(objs)
    top_k = max(1, len(all_solutions) // 4)
    top_indices = sorted_indices[:top_k]
    top_paths = [all_solutions[i][0] for i in top_indices.cpu().numpy()]
    top_costs = objs[top_indices]
    base_weights = 1.0 / (top_costs + EPS)
    weights = base_weights / base_weights.sum()
    max_path_len = max(len(path) for path in top_paths)
    padded_paths = []
    for path in top_paths:
        pad_len = max_path_len - len(path)
        padded_path = torch.cat([path, torch.full((pad_len,), -1, device=device, dtype=torch.long)])
        padded_paths.append(padded_path)
    padded_paths = torch.stack(padded_paths)
    u = padded_paths[:, :-1]
    v = padded_paths[:, 1:]
    u = torch.cat([u, padded_paths[:, -1].unsqueeze(1)], dim=1)
    v = torch.cat([v, padded_paths[:, 0].unsqueeze(1)], dim=1)
    valid_mask = (u != -1) & (v != -1)
    u_flat = u[valid_mask]
    v_flat = v[valid_mask]
    edge_indices = edge_to_idx_tensor[u_flat, v_flat]
    edge_valid_mask = (edge_indices >= 0) & (edge_indices < n_edges)
    valid_edge_indices = edge_indices[edge_valid_mask]
    u_flat = u_flat[edge_valid_mask]
    v_flat = v_flat[edge_valid_mask]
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

def gen_distance_matrix(tsp_coordinates):
    '''
    Args:
        tsp_coordinates: torch tensor [n_nodes, 2] for node coordinates
    Returns:
        distance_matrix: torch tensor [n_nodes, n_nodes] for EUC distances
    '''
    n_nodes = len(tsp_coordinates)
    distances = torch.norm(tsp_coordinates[:, None] - tsp_coordinates, dim=2, p=2)
    distances[torch.arange(n_nodes), torch.arange(n_nodes)] = 1e9  # note here
    return distances


def gen_pyg_data(tsp_coordinates, k_sparse):
    '''
    Args:
        tsp_coordinates: torch tensor [n_nodes, 2] for node coordinates
    Returns:
        pyg_data: pyg Data instance
        distances: distance matrix
    '''
    n_nodes = len(tsp_coordinates)
    distances = gen_distance_matrix(tsp_coordinates)
    topk_values, topk_indices = torch.topk(distances,
                                           k=k_sparse,
                                           dim=1, largest=False)
    edge_index = torch.stack([
        torch.repeat_interleave(torch.arange(n_nodes).to(topk_indices.device),
                                repeats=k_sparse),
        torch.flatten(topk_indices)
    ])
    edge_attr = topk_values.reshape(-1, 1)
    pyg_data = Data(x=tsp_coordinates, edge_index=edge_index, edge_attr=edge_attr)
    return pyg_data, distances


def load_val_dataset(n_node, k_sparse, device):
    val_list = []
    val_tensor = torch.load(f'../data/tsp/valDataset-{n_node}.pt')
    for instance in val_tensor:
        instance = instance.to(device)
        data, distances = gen_pyg_data(instance, k_sparse=k_sparse)
        val_list.append((data, distances))
    return val_list


def load_test_dataset(n_node, k_sparse, device):
    val_list = []
    val_tensor = torch.load(f'../data/tsp/testDataset-{n_node}.pt')
    for instance in val_tensor:
        instance = instance.to(device)
        data, distances = gen_pyg_data(instance, k_sparse=k_sparse)
        val_list.append((data, distances))
    return val_list


if __name__ == "__main__":
    pass