import time
import torch

from rcpsp_inst import *
from net import Net
from aco import ACO_RCPSP
import random
import logging
from datetime import datetime
from tqdm import tqdm

torch.manual_seed(1234)

lr = 3e-4
EPS = 1e-10
ALPHA = 0.05
T=10
device = 'cpu'
# device = 'cuda:0'
print(device)
current_date = datetime.now().strftime('%Y-%m-%d')
log_filename = f'log/rcpsp_train_log_{current_date}.txt'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',datefmt='%Y-%m-%d %H:%M',
    handlers=[
        logging.FileHandler(log_filename),
    ]
)

logger = logging.getLogger()

def train_instance(model, optimizer, rcpsp: RCPSPInstance, n_ants):
    model.train()
    pyg_data = rcpsp.to_pyg_data(device)
    # heu_vec = model(pyg_data)
    # heu_mat = model.reshape(pyg_data, heu_vec) + EPS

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
        train=True,
        pheromone_delta=phero_delta_mat
    )

    for _ in range(T):
        all_solutions = []
        paths, costs, _ = aco.sample()
        all_solutions.extend([(paths[:, i], costs[i]) for i in range(n_ants)])
        dynamic_feat = encode_all_features(
            all_solutions, edge_to_idx_tensor, pyg_data.edge_index.shape[1], device
        )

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

    # costs, log_probs = aco.sample()
    # assert log_probs is not None
    # assert pyg_data.num_nodes is not None
    # baseline = costs.mean()
    # reinforce_loss = torch.sum((costs - baseline) * log_probs.sum(dim=0)) / n_ants

    loss = reinforce_loss / rcpsp.n
    best_cost, best_idx = final_costs.min(dim=0)
    best_log_prob = final_log_probs.sum(dim=0)[best_idx]
    ml_loss = -best_log_prob/rcpsp.n
    lambda_ml = 0.05
    total_loss = loss + lambda_ml * ml_loss
    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=1.0, norm_type=2)
    optimizer.step()
    return reinforce_loss.item()

@torch.no_grad()
def infer_instance(model, rcpsp, n_ants):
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
        train=True,
        pheromone_delta=phero_delta_mat
    )

    paths, costs, _ = aco.sample()
    baseline = costs.mean()
    best_sample_cost = torch.min(costs)
    #best_aco_cost = result.cost
    #return baseline.item(), best_sample_cost.item(), best_aco_cost
    return baseline.item(), best_sample_cost.item(), best_sample_cost


def train_epoch(trainset,
                n_ants,
                steps_per_epoch,
                net,
                optimizer
                ):
    losses = []
    for _ in range(steps_per_epoch):
        data = trainset[random.randint(0, len(trainset) - 1)]
        loss = train_instance(net, optimizer, data, n_ants)
        losses.append(loss)
    return losses


@torch.no_grad()
def validation(n_ants, epoch, net, val_dataset):
    sum_bl, sum_sample_best, sum_aco_best = 0, 0, 0
    for instance in val_dataset:
        bl, sample_best, aco_best = infer_instance(net, instance, n_ants)
        sum_bl += bl
        sum_sample_best += sample_best
        sum_aco_best += aco_best

    n_val = len(val_dataset)
    avg_bl, avg_sample_best, avg_aco_best = sum_bl / n_val, sum_sample_best / n_val, sum_aco_best / n_val
    # if animator:
    #     animator.add(epoch + 1, (avg_bl, avg_sample_best, avg_aco_best))
    return avg_bl, avg_sample_best, avg_aco_best


def train(n_node, n_ants, steps_per_epoch, epochs):
    net = Net().to(device)
    trainset, testset = load_dataset(f"../data/rcpsp/j{n_node}rcp")
    testset = testset[:20]
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    # animator = Animator(xlabel='epoch', xlim=[0, epochs],
    #                     legend=["Avg. sample obj.", "Best sample obj.", "Best ACO obj."])

    avg_bl, avg_best, avg_aco_best = validation(n_ants, -1, net, testset)
    val_results = [(avg_bl, avg_best, avg_aco_best)]
    loss_list = []

    sum_time = 0
    for epoch in tqdm(range(0, epochs)):
        start = time.time()
        losses = train_epoch(trainset, n_ants, steps_per_epoch, net, optimizer)
        sum_time += time.time() - start
        avg_bl, avg_sample_best, avg_aco_best = validation(n_ants, epoch, net, testset)
        val_results.append((avg_bl, avg_sample_best, avg_aco_best))
        loss_list.append(sum(losses))

    print('total training duration:', sum_time)
    logger.info(f'\ntotal training duration: {sum_time}')
    for epoch in range(epochs):
        logger.info(f'epoch {epoch} loss: {loss_list[epoch]}, val:{val_results[epoch]}')
        print(f'[epoch {epoch}] loss:', loss_list[epoch], "val:", val_results[epoch])

    torch.save(net.state_dict(), f'../pretrained/rcpsp/rcpsp{n_node}-{net.emb_net.feats}.pt')

if __name__ == "__main__":
    for n_node in [30,60,120]:
        # j30
        n_ants = 20
        print('n_node:',n_node)
        logger.info(f'\nn_node: {n_node}')
        steps_per_epoch = 32
        epochs = 100
        train(n_node, n_ants, steps_per_epoch, epochs)