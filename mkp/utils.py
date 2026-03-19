import torch
from torch import Tensor
import numpy as np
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

def gen_instance(n, m, device):
    '''
    Generate *well-stated* MKP instances
    Args:
        n: # of knapsacks
        m: # of constraints, a.k.a., the problem dimensionality 
    '''
    prize = torch.rand(size=(n,), device=device)
    weight_matrix = torch.rand(size=(n, m), device=device)
    max_weight, _ = torch.max(weight_matrix, dim=0)
    sum_weight = torch.sum(weight_matrix, dim=0)
    constraints = []
    for idx in range(m):
        constraint = np.random.uniform(low=max_weight[idx].item(), high=sum_weight[idx].item())
        constraints.append(constraint)
    constraints = torch.tensor(constraints, device=device)
    # after norm, constraints are all n//2
    weight_matrix = weight_matrix * (n//2) / constraints.unsqueeze(0) 
    return prize, weight_matrix # (n, ), (n, m)

def gen_pyg_data(prize, weight_matrix):
    device = prize.device
    n = prize.size(0)
    x = weight_matrix
    nodes = torch.arange(n, device=device)
    u = nodes.repeat(n)
    v = torch.repeat_interleave(nodes, n)
    edge_attr = prize.repeat(n).unsqueeze(-1)
    pyg_data = Data(x=x, edge_index=torch.stack((u, v)), edge_attr=edge_attr)
    return pyg_data

def load_val_dataset(problem_size, device):
    val_list = []
    dataset = torch.load(f'../data/mkp/valDataset-{problem_size}.pt', map_location=device)
    for i in range(len(dataset)):
        val_list.append((dataset[i, :, 0], dataset[i, :, 1:]))
    return val_list

def load_test_dataset(problem_size, device):
    val_list = []
    dataset = torch.load(f'../data/mkp/testDataset-{problem_size}.pt', map_location=device)
    for i in range(len(dataset)):
        val_list.append((dataset[i, :, 0], dataset[i, :, 1:]))
    return val_list

if __name__ == '__main__':
    # generate val and test dataset
    import pathlib
    pathlib.Path('../data/mkp').mkdir(parents=False, exist_ok=True) 
    M = 5
    torch.manual_seed(12345)
    for problem_size in [20,50,100]:
        valDataset = []
        for _ in range(100):
            prize, weight = gen_instance(problem_size, M, 'cpu')
            valDataset.append(torch.cat((prize.unsqueeze(1), weight), dim=1))
        valDataset = torch.stack(valDataset)
        torch.save(valDataset, f'../data/mkp/valDataset-{problem_size}.pt')
        
    torch.manual_seed(123456)
    for problem_size in [20,50,100]:
        testDataset = []
        for _ in range(100):
            prize, weight = gen_instance(problem_size, M, 'cpu')
            testDataset.append(torch.cat((prize.unsqueeze(1), weight), dim=1))
        testDataset = torch.stack(testDataset)
        torch.save(testDataset, f'../data/mkp/testDataset-{problem_size}.pt')
            
    
    