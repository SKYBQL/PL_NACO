import time
import torch
import logging
from net import Net
from rcpsp_inst import *
from aco import ACO_RCPSP
from datetime import datetime
from tqdm import tqdm

lr = 1e-3
EPS = 1e-10
ALPHA = 0.05
T=20
# device = 'cuda:0'
device = 'cpu'
print(device)
acoparam = dict(elitist = True, min_max = True)
current_date = datetime.now().strftime('%Y-%m-%d')

log_filename = f'log/rcpsp_test_log_{current_date}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),  # 输出到日志文件
    ]
)
logger = logging.getLogger()

@torch.no_grad()
def infer_instance(model, rcpsp, n_ants, t_aco_diff):
    if model:
        model.eval()
        pyg_data = rcpsp.to_pyg_data(device)
        n_nodes = pyg_data.x.shape[0]
        edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_nodes, device)
        init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, pyg_data.edge_index.shape[1], device)
        heu_vec, phero_delta_vec = model(pyg_data, init_dynamic_feat)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS
        phero_delta_mat = model.reshape(pyg_data, phero_delta_vec)

        aco = ACO_RCPSP(
            rcpsp,
            n_ants=n_ants,
            heuristic=None,
            device=device,
            pheromone_delta=phero_delta_mat,
            **acoparam
        )

    else:
        aco = ACO_RCPSP(
            rcpsp,
            n_ants=n_ants,
            device=device,
            **acoparam
        )

    results = torch.zeros(size=(len(t_aco_diff),), device=device)
    for i, t in enumerate(t_aco_diff):
       best_cost = aco.run(n_iterations=t, model=model, pyg_data=pyg_data, edge_to_idx_tensor=edge_to_idx_tensor).cost
       results[i] = best_cost
    return results


@torch.no_grad()
def test(dataset, model, n_ants, t_aco):
    #_t_aco = [0] + t_aco
    #t_aco_diff = [_t_aco[i + 1] - _t_aco[i] for i in range(len(_t_aco) - 1)]
    t_aco_diff = torch.diff(torch.tensor([0] + t_aco, device=device))
    sum_results = torch.zeros(size=(len(t_aco_diff),), device=device)
    start = time.time()
    for i, instance in enumerate(tqdm(dataset)):
        if i % 10 ==0:
            logger.info(f"Progress: {i}/100 completed")
        results = infer_instance(model, instance, n_ants, t_aco_diff)
        #sum_results += results
        sum_results.add_(results)
    end = time.time()

    return sum_results / len(dataset), end - start

if __name__ == "__main__":
    for n_node in [30,60,120]:
        print('n_node:',n_node)
        n_ants = 20
        #n_node = 30
        logger.info(f'n_node: {n_node}')
        t_aco = [1, 10, 20, 30, 40, 50, 100]
        #t_aco = [1, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
        #t_aco = [1, 100, 500, 1000, 1500, 2000]
        Tt=t_aco[-1]
        logger.info(f'Tt: {Tt}')

        _, test_list = load_dataset(f"../data/rcpsp/j{n_node}rcp")

        net_tsp = Net().to(device)
        net_tsp.load_state_dict(torch.load(f'../pretrained/rcpsp/rcpsp{n_node}-5.pt', map_location=device))
        avg_aco_best, duration = test(test_list, net_tsp, n_ants, t_aco)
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
        # ACO
        print('ACO')
        avg_aco_best, duration = test(test_list, None, n_ants, t_aco)
        print('total duration: ', duration)

        logger.info('ACO Test Results:')
        logger.info(f'Total duration: {duration:.2f}s')
        current_date = datetime.now().strftime('%Y-%m-%d')
        result_filename = f"./testResult/my0-aco-{Tt}-{n_node}-{current_date}.txt"
        with open(result_filename, "a") as f:
            for i, t in enumerate(t_aco):
                line = f"{t} {avg_aco_best[i].item()}\n"
                f.write(line)  # 写入 T 和 avg_aco_best[i]
                print("T={}, average cost is {}.".format(t, avg_aco_best[i]))
                logger.info(f"T={t}, average cost is {avg_aco_best[i]}.")