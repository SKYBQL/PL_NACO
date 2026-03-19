import time
import torch
import logging
from torch.distributions import Categorical, kl
from tqdm import tqdm

from net import Net
from aco import ACO
from utils import *
from datetime import datetime

torch.manual_seed(1234)

lr = 3e-4
M = 5
device = 'cuda:0'
print(device)
T=10

current_date = datetime.now().strftime('%Y-%m-%d')
log_filename = f'log/tsp_train_log_{current_date}.txt'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),
    ]
)

logger = logging.getLogger()

def train_instance(model, optimizer, prize, weight, n_ants, n):
    model.train()
    src = gen_pyg_data(prize, weight)
    pyg_data=src
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n, device)
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
    heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)
    aco = ACO(
        prize=prize,
        weight=weight,
        n_ants=n_ants,
        heuristic=None,
        device=device,
        pheromone_delta=phero_delta_mat
        )
    for _ in range(T):
        all_solutions = []
        sols, objs, _ = aco.sample()
        all_solutions.extend([(sols.permute(1, 0)[i], objs[i]) for i in range(n_ants)])
        dynamic_feat = encode_all_features(all_solutions, edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
        best_obj, best_idx = objs.max(dim=0)
        aco.update_pheronome(
            sols.permute(1, 0), objs, best_obj, best_idx,
            model=model,
            pyg_data=pyg_data,
            dynamic_feat=dynamic_feat
        )
    final_sols, final_objs, final_log_probs = aco.sample()
    baseline = final_objs.mean().detach()
    reinforce_loss = torch.sum((baseline - final_objs) * final_log_probs.sum(dim=0)) / n_ants
    best_cost, best_idx = final_objs.max(dim=0)
    best_log_prob = final_log_probs.sum(dim=0)[best_idx]
    ml_loss = -best_log_prob
    lambda_ml = 0.05
    total_loss = reinforce_loss + lambda_ml * ml_loss
    #reinforce_loss = torch.sum((baseline - objs) * log_probs.sum(dim=0)) / aco.n_ants
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

@torch.no_grad()
def infer_instance(model, prize, weight, n_ants, n_nodes):
    model.eval()
    src = gen_pyg_data(prize, weight)
    pyg_data=src
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_nodes, device)
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
    heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)
    aco = ACO(
        prize=prize,
        weight=weight,
        n_ants=n_ants,
        heuristic=None,
        device=device,
        pheromone_delta=phero_delta_mat
        )
    final_sols, final_objs, _ = aco.sample()
    return final_objs.mean().item(), final_objs.max().item()

def train_epoch(problem_size,
                n_ants, 
                epoch, 
                steps_per_epoch, 
                net, 
                optimizer
                ):
    for _ in range(steps_per_epoch):
        prize, weight = gen_instance(problem_size, m=M, device=device)
        train_instance(net, optimizer, prize, weight, n_ants, problem_size)


@torch.no_grad()
def validation(n_ants, epoch, net, valDataset, problem_size):
    sum_bl, sum_sample_best = 0, 0
    n_val = 100
    for prize, weight in valDataset:
        bl, sample_best = infer_instance(net, prize, weight, n_ants, problem_size)
        sum_bl += bl
        sum_sample_best += sample_best
        
    avg_bl, avg_sample_best = sum_bl/n_val, sum_sample_best/n_val
    return avg_bl, avg_sample_best

def train(problem_size, n_ants, steps_per_epoch, epochs):
    net = Net().to(device)
    print('total params:', sum(p.numel() for p in net.parameters()))
    logger.info(f'total params:{sum(p.numel() for p in net.parameters())}')
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0)
    
    valDataset = load_val_dataset(problem_size, device)
    avg_bl, avg_best = validation(n_ants, -1, net, valDataset, problem_size)
    val_results = [(avg_bl, avg_best)]
    
    all_time_best = 0
    sum_time = 0
    for epoch in tqdm(range(0, epochs)):
        start = time.time()
        train_epoch(problem_size, n_ants, epoch, steps_per_epoch, net, optimizer)
        sum_time += time.time() - start
        avg_bl, avg_sample_best = validation(n_ants, epoch, net, valDataset, problem_size)
        val_results.append((avg_bl, avg_sample_best))
        if avg_sample_best > all_time_best:
            all_time_best = avg_sample_best
            print(f'------save ckpt {epoch}-------')
            torch.save(net.state_dict(), f'../pretrained/mkp/mkp{problem_size}.pt')
        
    print('total training duration:', sum_time)
    logger.info(f'\ntotal training duration: {sum_time}')
    
    for epoch in range(-1, epochs):
        print(f'epoch {epoch}:', val_results[epoch+1])
        logger.info(f'epoch {epoch}: {val_results[epoch + 1]}')

    
if __name__ == '__main__':
    for n_node in [20,50,100]:
        print('n_node:',n_node)
        logger.info(f'n_node:{n_node}')
        n_ants = 50
        steps_per_epoch = 64
        epochs = 10
        train(n_node, n_ants, steps_per_epoch, epochs)