import time
import logging
from d2l.torch import Animator
from net import Net
from aco import ACO
from utils import *
from datetime import datetime
from tqdm import tqdm

torch.manual_seed(1234)
lr = 3e-4
EPS = 1e-10
T = 10
device = 'cuda:0'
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

def train_instance(n, model, optimizer, n_ants):
    model.train()
    demands, distances = gen_instance(n, device)
    pyg_data = gen_pyg_data(demands, distances, device)
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n, device)
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
    heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)
    aco = ACO(
        distances=distances,
        demand=demands,
        n_ants=n_ants,
        heuristic=heu_mat,
        device=device,
        pheromone_delta=phero_delta_mat
    )
    for _ in range(T):
        all_solutions = []
        paths, costs, _ = aco.sample()
        all_solutions.extend([(paths[:, i], costs[i]) for i in range(n_ants)])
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
    reinforce_loss = torch.sum((final_costs - baseline) * final_log_probs.sum(dim=0)) / n_ants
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
def infer_instance(n, model, n_ants):
    model.eval()
    demands, distances = gen_instance(n, device)
    pyg_data = gen_pyg_data(demands, distances, device)
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n, device)
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
    heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)
    aco = ACO(
        distances=distances,
        demand=demands,
        n_ants=n_ants,
        heuristic=heu_mat,
        device=device,
        pheromone_delta=phero_delta_mat
    )
    final_paths, final_costs, _ = aco.sample()
    aco.run(
        n_iterations=T,
        model=model,
        pyg_data=pyg_data,
        edge_to_idx_tensor=edge_to_idx_tensor
    )
    baseline = final_costs.mean()
    best_sample_cost = torch.min(final_costs)
    best_aco_cost = aco.lowest_cost
    return baseline.item(), best_sample_cost.item(), best_aco_cost.item()

def train_epoch(n_node,
                n_ants,
                steps_per_epoch,
                net,
                optimizer
                ):
    for _ in range(steps_per_epoch):
        train_instance(n_node, net, optimizer, n_ants)

@torch.no_grad()
def validation(n_node, n_ants, epoch, net, animator=None):
    sum_bl, sum_sample_best, sum_aco_best = 0, 0, 0
    n_val = 100
    for _ in range(n_val):
        bl, sample_best, aco_best = infer_instance(n_node, net, n_ants)
        sum_bl += bl; sum_sample_best += sample_best; sum_aco_best += aco_best
    avg_bl, avg_sample_best, avg_aco_best = sum_bl/n_val, sum_sample_best/n_val, sum_aco_best/n_val
    if animator:
        animator.add(epoch+1, (avg_bl, avg_sample_best, avg_aco_best))
    return avg_bl, avg_sample_best, avg_aco_best

def train(n_node, n_ants, steps_per_epoch, epochs):
    net = Net().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    animator = Animator(xlabel='epoch', xlim=[0, epochs],
                        legend=["Avg. sample obj.", "Best sample obj.", "Best ACO obj."])
    avg_bl, avg_best, avg_aco_best = validation(n_node, n_ants, -1, net, animator)
    val_results = [(avg_bl, avg_best, avg_aco_best)]
    val_best = 1e10
    sum_time = 0
    for epoch in tqdm(range(0, epochs)):
        start = time.time()
        train_epoch(n_node, n_ants, steps_per_epoch, net, optimizer)
        sum_time += time.time() - start
        avg_bl, avg_best, avg_aco_best = validation(n_node, n_ants, epoch, net, animator)
        print(avg_bl, avg_best, avg_aco_best)
        val_results.append((avg_bl, avg_best, avg_aco_best))
        if avg_aco_best < val_best:
            val_best = avg_aco_best
            torch.save(net.state_dict(), f'../pretrained/cvrp/cvrp{n_node}.pt')

    print('total training duration:', sum_time)
    logger.info(f'\ntotal training duration: {sum_time}')

    for epoch in range(-1, epochs):
        print(f'epoch {epoch}:', val_results[epoch + 1])
        logger.info(f'epoch {epoch}: {val_results[epoch + 1]}')


if __name__ == "__main__":
    for n_node in [20,50,100]:
        print('n_node:', n_node)
        #n_node, n_ants = 20, 20
        #n_node, n_ants = 100, 50
        n_ants = 50
        steps_per_epoch = 128
        epochs = 10
        train(n_node, n_ants, steps_per_epoch, epochs)