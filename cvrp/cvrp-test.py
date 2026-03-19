import time
import torch
import logging
from tqdm import tqdm
from datetime import datetime
from torch.distributions import Categorical, kl

from net import Net
from aco import ACO
from utils import *

torch.manual_seed(1234)

EPS = 1e-10
# device = 'cpu'
device = 'cuda:0'
print(device)

current_date = datetime.now().strftime('%Y-%m-%d')
log_filename = f'log/test_log_{current_date}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),
    ]
)

logger = logging.getLogger()

@torch.no_grad()
def infer_instance(model, demands, distances, n_ants, t_aco_diff, n_node):
    model.eval()
    pyg_data = gen_pyg_data(demands, distances, device)
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_node, device)
    n_edges = pyg_data.edge_index.shape[1]
    init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, n_edges, device)
    heu_vec, pheromone_delta_vec = model(pyg_data, init_dynamic_feat)
    pheromone_delta_mat = model.reshape(pyg_data, pheromone_delta_vec)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    aco = ACO(
        distances=distances,
        demand=demands,
        n_ants=n_ants,
        heuristic=heu_mat,
        device=device,
        pheromone_delta=pheromone_delta_mat
    )

    results = torch.zeros(size=(len(t_aco_diff),), device=device)
    for i, t in enumerate(t_aco_diff):
        best_cost = aco.run(
            n_iterations=t,
            model=model,
            pyg_data=pyg_data,
            edge_to_idx_tensor=edge_to_idx_tensor
        )
        results[i] = best_cost
    return results


@torch.no_grad()
def test(dataset, model, n_ants, t_aco, n_node):
    _t_aco = [0] + t_aco
    t_aco_diff = [_t_aco[i + 1] - _t_aco[i] for i in range(len(_t_aco) - 1)]
    sum_results = torch.zeros(size=(len(t_aco_diff),), device=device)
    start = time.time()
    i = 0
    for demands, distances in tqdm(dataset):
        if i % 10 == 0:
            logger.info(f"Progress: {i}/100 completed")
        results = infer_instance(model, demands, distances, n_ants, t_aco_diff, n_node)
        sum_results += results
        i = i + 1
    end = time.time()

    return sum_results / len(dataset), end - start


n_ants = 20
t_aco = [1, 10, 20, 30, 40, 50, 100]
#t_aco = [1, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
Tt=t_aco[-1]

if __name__ == "__main__":
    for n_node in [20,50,100]:
        print('n_node:',n_node)
        test_list = load_test_dataset(n_node, device)
        net = Net().to(device)
        net.load_state_dict(torch.load(f'../pretrained/cvrp/cvrp{n_node}.pt', map_location=device))
        avg_aco_best, duration = test(test_list, net, n_ants, t_aco, n_node)
        print('total duration: ', duration)

        current_date = datetime.now().strftime('%Y-%m-%d')
        result_filename = f"./testResult/my10-116-noheu-{n_node}-{Tt}-{current_date}.txt"
        with open(result_filename, "a") as f:
            for i, t in enumerate(t_aco):
                line = f"{t} {avg_aco_best[i].item()}\n"
                f.write(line)
                print("T={}, average obj. is {}.".format(t, avg_aco_best[i]))
                logging.info(f"T={t}, average cost is {avg_aco_best[i]}")
    
        # ACO
        avg_aco_best, duration = test(test_list, None, n_ants, t_aco)
        print('total duration: ', duration)
        result_filename = f"./testResult/my0-aco{n_node}-{Tt}-test_results-{current_date}.txt"
        with open(result_filename, "a") as f:
            for i, t in enumerate(t_aco):
                line = f"{t} {avg_aco_best[i].item()}\n"
                f.write(line)
                print("T={}, average obj. is {}.".format(t, avg_aco_best[i]))
                logging.info(f"T={t}, average cost is {avg_aco_best[i]}")