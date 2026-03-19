import time
import torch
import logging
from torch.distributions import Categorical, kl
from d2l.torch import Animator

from net import Net
from aco import ACO
from utils import gen_pyg_data, load_val_dataset
from datetime import datetime
from tqdm import tqdm

from utils import *

torch.manual_seed(1234)

lr = 3e-4
EPS = 1e-10
# T=20
T=10
# T1=5
device = 'cuda:0'
print(device)
current_date = datetime.now().strftime('%Y-%m-%d')
log_filename = f'log/train_log_{current_date}.txt'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),
    ]
)

logger = logging.getLogger()
def train_instance(model, optimizer, pyg_data, distances, n_ants, n_nodes):
    model.train()
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_nodes, device)
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
    heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)
    aco = ACO(
        n_ants=n_ants,
        heuristic=None,
        distances=distances,
        device=device,
        pheromone_delta=phero_delta_mat
    )
    for _ in range(T):
        all_solutions = []
        paths, costs, _ = aco.sample()
        all_solutions.extend([(paths[:,i], costs[i]) for i in range(n_ants)])
        dynamic_feat = encode_all_features(all_solutions, edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
        best_obj, best_idx = costs.min(dim=0)
        aco.update_pheronome(
            paths, costs, best_obj, best_idx,
            model=model,
            pyg_data=pyg_data,
            dynamic_feat=dynamic_feat
        )
    final_paths, final_costs, final_log_probs = aco.sample()
    baseline = final_costs.mean().detach()
    reinforce_loss = torch.sum((final_costs-baseline) * final_log_probs.sum(dim=0)) / n_ants
    best_cost, best_idx = final_costs.min(dim=0)
    best_log_prob = final_log_probs.sum(dim=0)[best_idx]
    ml_loss = -best_log_prob
    lambda_ml = 0.05
    total_loss = reinforce_loss + lambda_ml * ml_loss
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

@torch.no_grad()
def infer_instance(model, pyg_data, distances, n_ants, n_nodes):
    model.eval()
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_nodes, device)
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
    heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)
    aco = ACO(
        n_ants=n_ants,
        heuristic=None,
        distances=distances,
        device=device,
        pheromone_delta=phero_delta_mat
    )
    final_paths, final_costs, _ = aco.sample()
    baseline = final_costs.mean()
    best_sample_cost = torch.min(final_costs)
    best_aco_cost = aco.lowest_cost
    # return baseline, best_sample_cost, best_aco_cost
    # return baseline.item(), best_sample_cost.item(), best_aco_cost.item()
    return baseline.item(), best_sample_cost.item(), best_sample_cost.item()


def train_epoch(n_node,
                n_ants,
                k_sparse,
                epoch,
                steps_per_epoch,
                net,
                optimizer
                ):
    for _ in range(steps_per_epoch):
        instance = torch.rand(size=(n_node, 2), device=device)
        data, distances = gen_pyg_data(instance, k_sparse=k_sparse)
        train_instance(net, optimizer, data, distances, n_ants, n_node)


@torch.no_grad()
def validation(n_ants, epoch, net, val_dataset, n_node):
    sum_bl, sum_sample_best, sum_aco_best = 0, 0, 0

    for data, distances in val_dataset:
        bl, sample_best, aco_best = infer_instance(net, data, distances, n_ants, n_node)
        sum_bl += bl
        sum_sample_best += sample_best
        sum_aco_best += aco_best

    n_val = len(val_dataset)
    avg_bl, avg_sample_best, avg_aco_best = sum_bl / n_val, sum_sample_best / n_val, sum_aco_best / n_val
    # if animator:
    #     animator.add(epoch + 1, (avg_bl, avg_sample_best, avg_aco_best))

    return avg_bl, avg_sample_best, avg_aco_best


def train(n_node, k_sparse, n_ants, steps_per_epoch, epochs):
    net = Net().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    val_list = load_val_dataset(n_node, k_sparse, device)
    # animator = Animator(xlabel='epoch', xlim=[0, epochs],
    #                     legend=["Avg. sample obj.", "Best sample obj.", "Best ACO obj."])

    avg_bl, avg_best, avg_aco_best = validation(n_ants, -1, net, val_list, n_node)
    print(avg_bl, avg_best, avg_aco_best)
    val_results = [(avg_bl, avg_best, avg_aco_best)]

    sum_time = 0
    for epoch in tqdm(range(0, epochs)):
        start = time.time()
        train_epoch(n_node, n_ants, k_sparse, epoch, steps_per_epoch, net, optimizer)
        sum_time += time.time() - start
        avg_bl, avg_sample_best, avg_aco_best = validation(n_ants, epoch, net, val_list, n_node)
        print(avg_bl, avg_sample_best, avg_aco_best)
        val_results.append((avg_bl, avg_sample_best, avg_aco_best))

    print('total training duration:', sum_time)
    logger.info(f'\ntotal training duration: {sum_time}')

    for epoch in range(-1, epochs):
        print(f'epoch {epoch}:', val_results[epoch + 1])
        logger.info(f'epoch {epoch}: {val_results[epoch + 1]}')

    torch.save(net.state_dict(), f'../pretrained/tsp/tsp{n_node}.pt')

if __name__ == "__main__":
    for n_node in [20,50,100]:
        print('n_node:',n_node)
        n_ants = 20
        if n_node==20:
            k_sparse = 10
            print('k_sparse:', k_sparse)
        elif n_node==100 or n_node==50:
            k_sparse = 20
            print('k_sparse:', k_sparse)
        else:
            k_sparse = 50
            print('k_sparse:', k_sparse)
        steps_per_epoch = 128
        epochs = 10
        train(n_node, k_sparse, n_ants, steps_per_epoch, epochs)

