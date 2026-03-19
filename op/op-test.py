import logging
import time
from net import Net
from aco import ACO
from utils import *
from datetime import datetime
from tqdm import tqdm

EPS = 1e-10
# device = 'cpu'
device = 'cuda:0'
print(device)
current_date = datetime.now().strftime('%Y-%m-%d')

log_filename = f'log/op_test_log_{current_date}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),
    ]
)
logger = logging.getLogger()

max_len = {
    20: 2,
    50: 3,
    100: 4,
    200: 5,
    300: 6,
}

def load_test_dataset(n_node, k_sparse, device):
    '''Return [(pyg_data, distance matrix, prizes)]
    '''
    val_list = []
    val_tensor = torch.load(f'../data/op/testDataset-{n_node}.pt')
    for coor in val_tensor:
        coor = coor.to(device)
        data, distances, prizes = gen_pyg_data(coor, k_sparse=k_sparse)
        val_list.append((data, distances, prizes))
    return val_list

@torch.no_grad()
def infer_instance(model, instance, k_sparse, n_ants, t_aco_diff, n_nodes):
    pyg_data, distances, prizes = instance
    edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, n_nodes, device)
    n_edges = pyg_data.edge_index.shape[1]
    if model:
        model.eval()
        init_dynamic_feat = encode_all_features([], edge_to_idx_tensor, n_edges, device)
        heu_vec, pheromone_delta_vec = model(pyg_data, init_dynamic_feat)
        pheromone_delta_mat = model.reshape(pyg_data, pheromone_delta_vec)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS

        aco = ACO(distances, prizes, max_len[len(prizes)], n_ants, heuristic=None,
                  device=device, k_sparse=k_sparse, pheromone_delta=pheromone_delta_mat)
    else:
        aco = ACO(distances, prizes, max_len[len(prizes)], n_ants, device=device, k_sparse=k_sparse)

    results = torch.zeros(size=(len(t_aco_diff),), device=device)
    for i, t in enumerate(t_aco_diff):
        best_obj, _ = aco.run(
            n_iterations=t,
            model=model,
            pyg_data=pyg_data,
            edge_to_idx_tensor=edge_to_idx_tensor
        )
        results[i] = best_obj
    return results

@torch.no_grad()
def test(dataset, model, n_ants, k_sparse, t_aco, n_node):
    _t_aco = [0] + t_aco
    t_aco_diff = [_t_aco[i + 1] - _t_aco[i] for i in range(len(_t_aco) - 1)]
    sum_results = torch.zeros(size=(len(t_aco_diff),), device=device)
    start = time.time()
    for i, instance in enumerate(tqdm(dataset, desc="Testing")):
        if i % 10 ==0:
            logger.info(f"Progress: {i}/100 completed")
        results = infer_instance(model, instance, k_sparse, n_ants, t_aco_diff, n_node)
        sum_results += results
    end = time.time()

    return sum_results / len(dataset), end - start

n_ants = 50
t_aco = [1, 10, 20, 30, 40, 50, 100]
#t_aco = [1, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
#t_aco = [1, 100, 500, 1000, 1500, 2000]
Tt=t_aco[-1]
sparse_table = {
    20: 10,
    50: 10,
    100: 20,
    200: 50,
    300: 50
}
if __name__ == "__main__":
    for n_node in [20,50,100]:
        print('n_node:',n_node)
        k_sparse = sparse_table[n_node]
        test_list = load_test_dataset(n_node, k_sparse, device)
        net = Net().to(device)
        net.load_state_dict(torch.load(f'../pretrained/op/op{n_node}.pt', map_location=device))
        avg_aco_best, duration = test(test_list, net, n_ants, k_sparse, t_aco, n_node)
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

        avg_aco_best, duration = test(test_list, None, n_ants, k_sparse, t_aco)
        print('total duration: ', duration)
        logger.info('ACO Test Results:')
        logger.info(f'Total duration: {duration:.2f}s')
        result_filename = f"./testResult/my0-op-aco-{Tt}-{n_node}-{current_date}.txt"
        with open(result_filename, "a") as f:
           for i, t in enumerate(t_aco):
               line = f"{t} {avg_aco_best[i].item()}\n"
               f.write(line)  # 写入 T 和 avg_aco_best[i]
               print("T={}, average cost is {}.".format(t, avg_aco_best[i]))
               logger.info(f"T={t}, average cost is {avg_aco_best[i]}.")