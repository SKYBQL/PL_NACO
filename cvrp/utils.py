import torch
from torch_geometric.data import Data

CAPACITY = 50
DEMAND_LOW = 1
DEMAND_HIGH = 9
DEPOT_COOR = [0.5, 0.5]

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

def gen_instance(n, device):
    locations = torch.rand(size=(n, 2), device=device)
    demands = torch.randint(low=DEMAND_LOW, high=DEMAND_HIGH+1, size=(n,), device=device)
    depot = torch.tensor([DEPOT_COOR], device=device)
    all_locations = torch.cat((depot, locations), dim=0)
    all_demands = torch.cat((torch.zeros((1,), device=device), demands))
    distances = gen_distance_matrix(all_locations)
    return all_demands, distances # (n+1), (n+1, n+1)

def gen_distance_matrix(tsp_coordinates):
    n_nodes = len(tsp_coordinates)
    distances = torch.norm(tsp_coordinates[:, None] - tsp_coordinates, dim=2, p=2)
    distances[torch.arange(n_nodes), torch.arange(n_nodes)] = 1e-10 # note here
    return distances

def gen_pyg_data(demands, distances, device):
    n = demands.size(0)
    nodes = torch.arange(n, device=device)
    u = nodes.repeat(n)
    v = torch.repeat_interleave(nodes, n)
    edge_index = torch.stack((u, v))
    edge_attr = distances.reshape(((n)**2, 1))
    x = demands
    pyg_data = Data(x=x.unsqueeze(1), edge_attr=edge_attr, edge_index=edge_index)
    return pyg_data

def load_test_dataset(problem_size, device):
    test_list = []
    dataset = torch.load(f'../data/cvrp/testDataset-{problem_size}.pt', map_location=device)
    for i in range(len(dataset)):
        test_list.append((dataset[i, 0, :], dataset[i, 1:, :]))
    return test_list

if __name__ == '__main__':
    import pathlib
    pathlib.Path('../data/cvrp').mkdir(parents=False, exist_ok=True) 
    torch.manual_seed(123456)
    for n in [20, 100, 500]:
        inst_list = []
        for _ in range(100):
            demands, distances = gen_instance(n, 'cpu')
            inst = torch.cat((demands.unsqueeze(0), distances), dim=0) # (n+2, n+1)
            inst_list.append(inst)
        testDataset = torch.stack(inst_list)
        torch.save(testDataset, f'../data/cvrp/testDataset-{n}.pt')
        