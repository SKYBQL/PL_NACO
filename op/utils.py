import torch
from torch import Tensor
from torch_geometric.data import Data
EPS = 1e-10
def build_edge_index_map(edge_index, n_nodes, device):
    n_total = n_nodes + 1
    edge_to_idx_tensor = torch.full((n_total, n_total), -1, dtype=torch.long, device=device)
    for i, (u, v) in enumerate(edge_index.t()):
        edge_to_idx_tensor[u.item(), v.item()] = i
        if u.item() != n_nodes and v.item() != n_nodes:
            edge_to_idx_tensor[v.item(), u.item()] = i
    return edge_to_idx_tensor

def encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, device):
    if not all_solutions:
        return torch.zeros(n_edges, device=device)
    objs = torch.tensor([sol[1].item() for sol in all_solutions], device=device, dtype=torch.float)
    sorted_indices = torch.argsort(objs, descending=True)
    top_k = max(1, len(all_solutions) // 4)
    top_indices = sorted_indices[:top_k]
    top_paths = [all_solutions[i][0] for i in top_indices.cpu().numpy()]
    top_objs = objs[top_indices]
    weights = top_objs / (top_objs.sum() + EPS)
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

def gen_prizes(coordinates: Tensor):
    n = len(coordinates)
    depot_coor = coordinates[0]
    distances = (coordinates - depot_coor).norm(p=2, dim=-1)
    prizes = 1 + torch.floor(99 * distances / distances.max())
    prizes /= prizes.max()
    return prizes

def gen_distance_matrix(coordinates):
    '''
    Args:
        _coordinates: torch tensor [n_nodes, 2] for node coordinates
    Returns:
        distance_matrix: torch tensor [n_nodes, n_nodes] for EUC distances
    '''
    n_nodes = len(coordinates)
    distances = torch.norm(coordinates[:, None] - coordinates, dim=2, p=2)
    distances[torch.arange(n_nodes), torch.arange(n_nodes)] = 1e9 # note here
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
    dis_to_depot = (tsp_coordinates - tsp_coordinates[0]).norm(dim=-1)
    prizes = gen_prizes(tsp_coordinates)
    x = torch.stack((dis_to_depot, prizes)).T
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
    pyg_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    return pyg_data, distances, prizes

def load_val_dataset(n_node, k_sparse, device):
    '''Return [(pyg_data, distance matrix, prizes)]
    '''
    val_list = []
    val_tensor = torch.load(f'../data/op/valDataset-{n_node}.pt')
    for coor in val_tensor:
        coor = coor.to(device)
        data, distances, prizes = gen_pyg_data(coor, k_sparse=k_sparse)
        val_list.append((data, distances, prizes))
    return val_list

def load_test_dataset(n_node, k_sparse, device):
    '''Return [(pyg_data, distance matrix, prizes)]
    '''
    val_list = []
    val_tensor = torch.load(f'../data/op/testDataset-{n_node}.pt')
    for coor in val_tensor:
        coor = coor.to(device)
        data, distances, prizes = gen_pyg_data(coor, k_sparse=k_sparse)
        val_list.append((data, distances, prizes))
    return val_list

if __name__ == "__main__":
    import pathlib
    pathlib.Path('../data/op').mkdir(parents=False, exist_ok=True) 
    torch.manual_seed(12345)
    for problem_size in [20]:
        coor = torch.rand(size=(30, problem_size, 2))
        torch.save(coor, f"../data/op/valDataset-{problem_size}.pt")
    torch.manual_seed(123456)
    for problem_size in [20]:
        coor = torch.rand(size=(100, problem_size, 2))
        torch.save(coor, f"../data/op/testDataset-{problem_size}.pt")