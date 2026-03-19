import torch
from torch.distributions import Categorical
import numpy as np
from copy import deepcopy
from net0 import Net
from utils import *
EPS = 1e-10

class ACO():

    def __init__(self,
                 distances,
                 prizes,
                 penalties,
                 n_ants=20, 
                 decay=0.9,
                 alpha=1,
                 beta=1,
                 elitist=False,
                 min_max=False,
                 pheromone=None,
                 heuristic=None,
                 min=None,
                 device='cpu',
                 pheromone_delta=None
                 ):
        
        self.n = prizes.size(0)
        self.distances = distances
        self.prizes = prizes
        self.penalties = penalties
        self.min_prizes = self.n / 4
        
        self.n_ants = n_ants
        self.decay = decay
        self.alpha = alpha
        self.beta = beta
        self.elitist = elitist
        self.min_max = min_max
        self.ants_idx = torch.arange(n_ants)
        
        if min_max:
            if min is not None:
                assert min > 1e-9
            else:
                min = 0.1
            self.min = min
            self.max = None

        if pheromone is None:
            self.base_pheromone = torch.ones_like(distances, device=device) * 0.1
            if pheromone_delta is not None:
                self.base_pheromone += pheromone_delta
            self.pheromone = self.base_pheromone.clone()
        else:
            self.base_pheromone = pheromone.clone()
            self.pheromone = pheromone.clone()
        _distances = deepcopy(self.distances)
        _distances[torch.arange(self.n), torch.arange(self.n)] = 1e9
        self.heuristic = (1e-10 + prizes.repeat(self.n, 1)) / _distances if heuristic is None else heuristic
        self.alltime_best_obj = 1e10
        self.alltime_best_sol = None
        self.device = device
        self.top5_solutions = []
        self.all_solutions = []
    
    def sample(self):
        sols, log_probs = self.gen_sol(require_prob=True)
        objs = self.gen_sol_obj(sols)
        return sols, objs, log_probs

    @torch.no_grad()
    def run(self, n_iterations, model=None, pyg_data=None, edge_to_idx_tensor=None):
        if edge_to_idx_tensor is None:
            edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, self.n, self.device)
        n_edges = pyg_data.edge_index.shape[1]
        for _ in range(n_iterations):
            all_solutions = []
            sols = self.gen_sol(require_prob=False)
            objs = self.gen_sol_obj(sols)
            all_solutions.extend([(sols.T[i], objs[i]) for i in range(self.n_ants)])
            dynamic_feat = encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, self.device)
            sols = sols.T
            best_obj, best_idx = objs.min(dim=0)
            if best_obj < self.alltime_best_obj:
                self.alltime_best_obj = best_obj
                self.alltime_best_sol = sols[best_idx]
                if self.min_max:
                    max = (self.n - 1) / self.alltime_best_obj
                    if self.max is None:
                        self.pheromone *= max/self.pheromone.max()
                    self.max = max
            self.update_pheronome(
                sols, objs, best_obj, best_idx,
                model=model,
                pyg_data=pyg_data,
                dynamic_feat=dynamic_feat
            )
            if self.min_max:
                self.pheromone[(self.pheromone > 1e-9) * (self.pheromone) < self.min] = self.min
                self.pheromone[self.pheromone > self.max] = self.max
            self.pheromone[self.pheromone < 1e-10] = 1e-10
        return self.alltime_best_obj, self.alltime_best_sol
       

    def update_pheronome(self, sols, objs, best_obj, best_idx, model=None, pyg_data=None, dynamic_feat=None):
        self.pheromone = self.pheromone * self.decay
        _, pheromone_delta_vec = model(pyg_data, dynamic_feat)
        pheromone_delta_mat = Net.reshape(pyg_data, pheromone_delta_vec)
        self.pheromone += pheromone_delta_mat
        self.pheromone[self.pheromone < 1e-10] = 1e-10
    
    @torch.no_grad()
    def gen_sol_obj(self, solutions):
        '''
        Args:
            solutions: (max_len, n_ants)
        '''
        u = solutions.permute(1, 0)
        v = torch.roll(u, shifts=-1, dims=1)
        length = torch.sum(self.distances[u[:, :-1], v[:, :-1]], dim=1)
        penalty_bool = self.gen_penalty_bool(u, self.n)
        penalty = []
        for ant_id in range(self.n_ants):
            ant_penalty = self.penalties[penalty_bool[ant_id]].sum()
            penalty.append(ant_penalty)
        return length + torch.stack(penalty)

    def gen_penalty_bool(self, sol, n):
        '''
        Args:
            sol: (n_ants, max_seq_len)
        '''
        n_ants = sol.size(0)
        seq_len = sol.size(1)
        expanded_nodes = torch.arange(n, device=self.device).repeat(n_ants, seq_len, 1)
        expanded_sol = torch.repeat_interleave(sol, n, dim=-1).reshape(n_ants, seq_len, n)
        return (torch.eq(expanded_nodes, expanded_sol)==0).all(dim=1)

    def gen_sol(self, require_prob=False):
        solutions = []
        log_probs_list = []

        cur_node = torch.zeros(size=(self.n_ants,), dtype=torch.int64, device=self.device)
        solutions = [cur_node]
        
        visit_mask = torch.ones(size=(self.n_ants, self.n), device=self.device)
        depot_mask = torch.ones(size=(self.n_ants, self.n), device=self.device) 
        depot_mask[: , 0] = 0
        collected_prize = torch.zeros(size=(self.n_ants,), device=self.device)
        done = False
        while not done:
            cur_node, log_prob = self.pick_node(visit_mask, depot_mask, cur_node, require_prob)
            # update solution and log_probs
            solutions.append(cur_node) 
            log_probs_list.append(log_prob)
            # update collected_prize and mask
            collected_prize += self.prizes[cur_node]
            if require_prob:
                visit_mask = visit_mask.clone()
                depot_mask = depot_mask.clone()
            visit_mask, depot_mask = self.update_mask(visit_mask, depot_mask, cur_node, collected_prize)
            done = self.check_done(cur_node)
        if require_prob:
            return torch.stack(solutions), torch.stack(log_probs_list)  # shape: [n_ant, max_seq_len]
        else:
            return torch.stack(solutions)
    
    def pick_node(self, visit_mask, depot_mask, cur_node, require_prob):
        pheromone = self.pheromone[cur_node] 
        heuristic = self.heuristic[cur_node] 
        dist = ((pheromone ** self.alpha) * (heuristic ** self.beta) * visit_mask * depot_mask)
        if dist.sum(dim=1).min() <= 0:
            dist = dist + EPS
        dist = dist / dist.sum(dim=1, keepdim=True)
        dist = Categorical(dist)
        item = dist.sample()
        log_prob = dist.log_prob(item) if require_prob else None
        return item, log_prob
    
    def update_mask(self, visit_mask, depot_mask, cur_node, collected_prize):
        # mask regular visted node
        visit_mask[self.ants_idx, cur_node] = 0
        # if at depot, mask all regular nodes, and unmask depot
        at_depot = cur_node == 0
        visit_mask[at_depot, 0] = 1
        visit_mask[at_depot, 1:] = 0
        # unmask the depot for in either case
        # 1) not at depot and enough prize collected
        depot_mask[(~at_depot) * (collected_prize > self.min_prizes), 0] = 1
        # 2) not at depot and all nodes visited
        depot_mask[(~at_depot) * ((visit_mask[:, 1:]==0).all(dim=1)), 0] = 1
        return visit_mask, depot_mask

    def check_done(self, cur_node):
        # is all at depot ?
        return (cur_node == 0).all()        

if __name__ == '__main__':
    torch.set_printoptions(precision=4,sci_mode=False)
    from utils import *
    device = 'cpu'
    dist_mat, prizes, penalties = gen_inst(100, device)
    aco = ACO(dist_mat, prizes, penalties)
    for i in range(1000):
        obj, _ = aco.run(1)
        print(obj)
    