import time
import torch
import logging
from tqdm import tqdm
from utils import *
from net import Net
from aco import ACO
from utils import gen_pyg_data, load_test_dataset
from datetime import datetime

torch.manual_seed(12345)

EPS = 1e-10
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(device)
current_date = datetime.now().strftime('%Y-%m-%d')
log_filename = f'log/test_log_{current_date}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),
    ]
)

logger = logging.getLogger()
@torch.no_grad()
def infer_instance(model, pyg_data, distances, n_ants, target_ts, k_sparse, n_nodes):
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_nodes, device)
    n_edges = pyg_data.edge_index.shape[1]
    if model:
        model.eval()
        init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, n_edges, device)
        heu_vec, pheromone_delta_vec = model(pyg_data, init_dynamic_feat)
        pheromone_delta_mat = model.reshape(pyg_data, pheromone_delta_vec)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS

        aco = ACO(
            n_ants=n_ants,
            heuristic=None,
            distances=distances,
            device=device,
            pheromone_delta=pheromone_delta_mat
        )
    else:
        aco = ACO(
            n_ants=n_ants,
            distances=distances,
            device=device
        )
        if k_sparse:
            aco.sparsify(k_sparse)

    max_t = max(target_ts)
    results=[]
    target_set = set(target_ts)
    for current_t in range(1,max_t+1):
        all_solutions = []
        paths = aco.gen_path(require_prob=False)
        costs = aco.gen_path_costs(paths)
        current_solutions = [(paths[:, j], costs[j]) for j in range(n_ants)]
        all_solutions.extend(current_solutions)
        dynamic_feat = encode_all_features(
            all_solutions,
            edge_to_idx_tensor,
            n_edges,
            device
        )
        best_cost, best_idx = costs.min(dim=0)
        if best_cost < aco.lowest_cost:
            aco.shortest_path = paths[:, best_idx]
            aco.lowest_cost = best_cost
        aco.update_pheronome(
            paths, costs, best_cost, best_idx,
            model=model,
            pyg_data=pyg_data,
            dynamic_feat=dynamic_feat
        )
        if current_t in target_set:
            results.append(aco.lowest_cost)
    result_dict = dict(zip(target_ts, results))
    return torch.tensor([result_dict[t] for t in target_ts], device=device)
    # results[i] = aco.lowest_cost


@torch.no_grad()
def test(dataset, model, n_ants, t_aco, k_sparse, n_nodes):
    # _t_aco = [0] + t_aco
    # t_aco_diff = [_t_aco[i + 1] - _t_aco[i] for i in range(len(_t_aco) - 1)]

    sum_results = torch.zeros(size=(len(t_aco),), device=device)
    start = time.time()
    for i, (pyg_data, distances) in enumerate(tqdm(dataset)):
        if i % 20 ==0:
            logger.info(f"Progress: {i}/1280 completed")
        results = infer_instance(model, pyg_data, distances, n_ants, t_aco, k_sparse, n_nodes)
        #sum_results += results
        sum_results.add_(results)
    end = time.time()
    return sum_results / len(dataset), end - start

if __name__ == "__main__":
    for n_node in [20,50,100]:
        print('n_node:',n_node)
        n_ants = 50
        #k_sparse = 10
        if n_node==20:
            k_sparse = 10
            print('k_sparse:', k_sparse)
        elif n_node==100 or n_node==50:
            k_sparse = 20
            print('k_sparse:', k_sparse)
        else:
            k_sparse = 50
            print('k_sparse:', k_sparse)
        #t_aco = [1, 10, 20, 30, 40, 50, 100]
        t_aco = [1, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
        Tt=t_aco[-1]
        test_list = load_test_dataset(n_node, k_sparse, device)
        net_tsp = Net().to(device)
        net_tsp.load_state_dict(torch.load(f'../pretrained/tsp/tsp{n_node}.pt', map_location=device))

        avg_aco_best, duration = test(test_list, net_tsp, n_ants, t_aco, k_sparse, n_node)
        print('total duration: ', duration)
        logger.info('Test Results:')
        logger.info(f'Total duration: {duration:.2f}s')
        current_date = datetime.now().strftime('%Y-%m-%d')
        result_filename = f"./testResult/my10-{Tt}-{n_node}-{current_date}.txt"
        with open(result_filename, "a") as f:
            for i, t in enumerate(t_aco):
                line = f"{t} {avg_aco_best[i].item()}\n"
                f.write(line)
                print("T={}, average cost is {}.".format(t, avg_aco_best[i]))
                logging.info(f"T={t}, average cost is {avg_aco_best[i]}")

        ######ACO#####
        avg_aco_best, duration = test(test_list, None, n_ants, t_aco, k_sparse)
        print('total duration: ', duration)
        logger.info('ACO Test Results:')
        logger.info(f'Total duration: {duration:.2f}s')
        result_filename = f"./testResult/my0-aco-{Tt}-{n_node}-{current_date}.txt"
        with open(result_filename, "a") as f:
            for i, t in enumerate(t_aco):
                line = f"{t} {avg_aco_best[i].item()}\n"
                f.write(line)
                print("T={}, average cost is {}.".format(t, avg_aco_best[i]))
                logger.info(f"T={t}, average cost is {avg_aco_best[i]}")