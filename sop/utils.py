import torch
from torch_geometric.data import Data
import pickle

EPS = 1e-10
def build_edge_index_map(edge_index, n_nodes, device):
    edge_to_idx_tensor = torch.full((n_nodes, n_nodes), -1, dtype=torch.long, device=device)
    for i, (u, v) in enumerate(edge_index.t()):
        edge_to_idx_tensor[u.item(), v.item()] = i
        if (edge_index.t()[:, 0] == v).any() and (edge_index.t()[:, 1] == u).any():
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
    weights = (1.0 / (top_costs + EPS)) / (1.0 / (top_costs + EPS)).sum()
    max_path_len = max(len(path) for path in top_paths)
    padded_paths = []
    for path in top_paths:
        pad_len = max_path_len - len(path)
        padded_path = torch.cat([path, torch.full((pad_len,), -1, device=device, dtype=torch.long)])
        padded_paths.append(padded_path)
    padded_paths = torch.stack(padded_paths)
    u = padded_paths[:, :-1]
    v = padded_paths[:, 1:]
    valid_mask = (u != -1) & (v != -1)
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
    dynamic_feat.scatter_add_(dim=0, index=valid_edge_indices, src=valid_weights)
    max_val = dynamic_feat.max()
    if max_val > EPS:
        dynamic_feat = dynamic_feat / max_val
    return dynamic_feat

def ordering_constraint_gen(n, rand=0.2):
    r = []
    for i in range(1, n):
        r.append((0, i))

    a = [i for i in range(1, n)]
    precede = [set() for i in range(1, n)]
    for i in range(n - 3, -1, -1):
        for j in range(i + 1, n - 1):
            if torch.rand(size=(1,)) > rand:
                continue
            precede[i].add(j)
            for k in precede[j]:
                precede[i].add(k)
                
        for j in precede[i]:
            r.append((a[i], a[j]))
    return r

def adjacency_mat_gen(n, r):
    c = torch.ones(size=(n, n))
    c[torch.arange(n), torch.arange(n)] = 0
    for i, j in r: # i precedes j
        c[j][i] = 0
    return c

def preceding_mat_gen(n, r):
    '''
    The preceding nodes of node i are marked with 1 in prec_mat[i, :]
    '''
    prec_mat = torch.zeros(size=(n, n))
    for i, j in r:
        prec_mat[j, i] = 1
    return prec_mat
    
def cost_mat_gen(n):
    distances = torch.rand(size=(n, n))
    job_processing_cost = distances[0, :]
    distances[1:, :] += job_processing_cost
    return distances

def training_instance_gen(n, device):
    distance = cost_mat_gen(n).to(device)
    r = ordering_constraint_gen(n)
    mask = preceding_mat_gen(n, r).to(device)
    adj_mat = adjacency_mat_gen(n, r).to(device)
    return distance, adj_mat, mask
    
def gen_pyg_data(distances, adj, device):
    edge_index = torch.nonzero(adj).T
    edge_attr = distances[adj.bool()].unsqueeze(-1)
    x = distances[0, :].unsqueeze(-1)
    pyg_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    return pyg_data

def load_test_dataset(n_node, device):
    with open(f"../data/sop/test{n_node}.pkl", "rb") as f:
        loaded_list = pickle.load(f)
    for i in range(len(loaded_list)):
        for j in range(len(loaded_list[0])):
            loaded_list[i][j] = loaded_list[i][j].to(device)
    return loaded_list

if __name__ == "__main__":
    import pathlib
    pathlib.Path('../data/sop').mkdir(parents=False, exist_ok=True) 
    torch.manual_seed(123456)
    problem_sizes = [20, 50, 100]
    dataset_size = 100
    for p_size in problem_sizes:
        dataset = []
        for _ in range(dataset_size):        
            distances, adj_mat, mask = training_instance_gen(p_size, 'cpu')
            dataset.append([distances, adj_mat, mask])
        with open(f"../data/sop/test{p_size}.pkl", "wb") as f:
            pickle.dump(dataset, f)
    
    