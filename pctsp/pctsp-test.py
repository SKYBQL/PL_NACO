import time

import logging

from net import Net
from aco import ACO
from utils import *
from datetime import datetime
from tqdm import tqdm


EPS = 1e-10
device = 'cuda:1'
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
def infer_instance(model, instance, n_ants, t_aco_diff):
    dist_mat, prizes, penalties = instance
    if model:
        model.eval()
        pyg_data = gen_pyg_data(prizes, penalties, dist_mat)
        n = prizes.size(0)
        edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n + 1, device)
        init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
        heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS
        phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)

        aco = ACO(dist_mat, prizes, penalties, n_ants, heuristic=None, device=device,
                  pheromone_delta=phero_delta_mat)
    else:
        aco = ACO(dist_mat, prizes, penalties, n_ants, device=device)
    results = torch.zeros(size=(len(t_aco_diff),), device=device)
    for i, t in enumerate(t_aco_diff):
        # best_cost, _ = aco.run(t)
        best_cost, _ = aco.run(n_iterations=t, model=model, pyg_data=pyg_data, edge_to_idx_tensor=edge_to_idx_tensor)
        results[i] = best_cost
    return results
    
@torch.no_grad()
def test(dataset, model, n_ants, t_aco):
    _t_aco = [0] + t_aco
    t_aco_diff = [_t_aco[i+1]-_t_aco[i] for i in range(len(_t_aco)-1)]
    sum_results = torch.zeros(size=(len(t_aco_diff),), device=device)
    start = time.time()
    i=0
    for instance in tqdm(dataset):
        if i % 20 ==0:
            logger.info(f"Progress: {i}/100 completed")
        results = infer_instance(model, instance, n_ants, t_aco_diff)
        sum_results += results
        i=i+1
    end = time.time()
    
    return sum_results / len(dataset), end-start


if __name__ == '__main__':
    n_ants = 20
    t_aco = [1, 10, 20, 30, 40, 50, 100]
    #t_aco = [1, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
    Tt=t_aco[-1]

    for n_node in [20,20,20,20,20]:
        print('n_node:',n_node)
        test_list = load_test_dataset(n_node, device)
        net = Net().to(device)
        net.load_state_dict(torch.load(f'../pretrained/pctsp/pctsp{n_node}.pt', map_location=device))
        avg_aco_best, duration = test(test_list, net, n_ants, t_aco)
        print('total duration: ', duration)
        logger.info('Test Results:')
        logger.info(f'Total duration: {duration:.2f}s')
        current_date = datetime.now().strftime('%Y-%m-%d')
        result_filename = f"./testResult/my10--{Tt}-{n_node}-{current_date}.txt"

        with open(result_filename, "a") as f:
            for i, t in enumerate(t_aco):
                line = f"{t} {avg_aco_best[i].item()}\n"
                f.write(line)
                print("T={}, average cost is {}.".format(t, avg_aco_best[i]))
                logging.info(f"T={t}, average cost is {avg_aco_best[i]}")

        avg_aco_best, duration = test(test_list, None, n_ants, t_aco)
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