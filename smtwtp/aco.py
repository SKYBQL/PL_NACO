import torch
from torch.distributions import Categorical
import utils
from net import Net
from utils import *
class ACO():

    def __init__(self,
                 due_time, # [n,]
                 weights,  # [n,]
                 processing_time, # [n]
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
        
        self.n = len(due_time)
        self.due_time = due_time
        self.weights = weights
        self.processing_time = processing_time
        
        self.n_ants = n_ants
        self.decay = decay
        self.alpha = alpha
        self.beta = beta
        self.elitist = elitist
        self.min_max = min_max
        
        if min_max:
            if min is not None:
                assert min > 1e-9
            else:
                min = 0.1
            self.min = min
            self.max = 1
        
        # if pheromone is None:
        #     self.pheromone = torch.ones(size=(self.n+1, self.n+1), device=device) # [n+1, n+1], includes dummy node 0
        #     if min_max:
        #         self.pheromone = self.pheromone * self.min
        # else:
        #     self.pheromone = pheromone

        # A Weighted Population Update Rule for PACO Applied to the Single Machine Total Weighted Tardiness Problem
        # perfer jobs with smaller due time, [n+1, n+1], includes dummy node 0
        self.heuristic = (1 / torch.cat([torch.tensor([1], device=device), self.due_time])).repeat(self.n+1, 1) if heuristic is None else heuristic

        if pheromone is None:
            self.base_pheromone = torch.ones(size=(self.n+1, self.n+1), device=device)*0.1
            if pheromone_delta is not None:
                self.base_pheromone += pheromone_delta
            self.pheromone = self.base_pheromone.clone()
        else:
            self.base_pheromone = pheromone.clone()
            self.pheromone = pheromone.clone()

        self.best_sol = None
        self.lowest_cost = float('inf')

        self.device = device
        self.top5_solutions = []
        self.all_solutions = []
    
    def sample(self):
        paths, log_probs = self.gen_path(require_prob=True)
        costs = self.gen_path_costs(paths)
        return paths, costs, log_probs

    @torch.no_grad()
    def run(self, n_iterations,  model=None, pyg_data=None, edge_to_idx_tensor=None):
        if edge_to_idx_tensor is None:
            edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, self.n, self.device)
        n_edges = pyg_data.edge_index.shape[1]
        for _ in range(n_iterations):
            all_solutions = []
            paths = self.gen_path(require_prob=False)
            costs = self.gen_path_costs(paths)
            all_solutions.extend([(paths[:, i], costs[i]) for i in range(self.n_ants)])
            dynamic_feat = encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, self.device)

            best_cost, best_idx = costs.min(dim=0)
            if best_cost < self.lowest_cost:
                self.best_sol = paths[:, best_idx]
                self.lowest_cost = best_cost
            self.update_pheronome(
                paths, costs, best_cost, best_idx,
                model=model,
                pyg_data=pyg_data,
                dynamic_feat=dynamic_feat
            )
            if self.min_max:
                self.pheromone[(self.pheromone > 1e-9) * (self.pheromone) < self.min] = self.min
                self.pheromone[self.pheromone > self.max] = self.max
            self.pheromone[self.pheromone < 1e-10] = 1e-10
        return self.lowest_cost

    def update_pheronome(self, paths, costs, best_cost, best_idx, model=None, pyg_data=None, dynamic_feat=None):
        self.pheromone = self.pheromone * self.decay
        _, pheromone_delta_vec = model(pyg_data, dynamic_feat)
        pheromone_delta_mat = Net.reshape(pyg_data, pheromone_delta_vec)
        self.pheromone += pheromone_delta_mat
        self.pheromone[self.pheromone < 1e-10] = 1e-10
    
    @torch.no_grad()
    def gen_path_costs(self, paths):
        paths = (paths - 1).T # due to the dummy node 0, (n_ants, problem_size)
        ants_time = self.processing_time[paths] # corresponding processing time (n_ants, problem_size)
        ants_presum_time = torch.stack([ants_time[:, :i].sum(dim=1) for i in range(1, self.n + 1)]).T # presum (total) time (n_ants, problem_size)
        ants_due_time = self.due_time[paths] # (n_ants, problem_size)
        ants_weights = self.weights[paths] # (n_ants, problem_size)
        diff = ants_presum_time - ants_due_time
        diff[diff < 0] = 0
        ants_weighted_tardiness = (ants_weights * diff).sum(dim=1)
        return ants_weighted_tardiness # (n_ants,)
        
    def gen_path(self, require_prob=False):
        '''
        Tour contruction for all ants
        Returns:
            paths: torch tensor with shape (problem_size, n_ants), paths[:, i] is the constructed tour of the ith ant
            log_probs: torch tensor with shape (problem_size, n_ants), log_probs[i, j] is the log_prob of the ith action of the jth ant
        '''
        start = torch.zeros(size=(self.n_ants,), dtype=torch.long, device=self.device)
        
        visit_mask = torch.ones(size=(self.n_ants, self.n + 1), device=self.device)
        visit_mask[:, 0] = 0 # exlude the dummy node (starting node) 0
                
        paths_list = [] # paths_list[i] is the ith action (tensor) for all ants
        log_probs_list = [] # log_probs_list[i] is the ith log_prob (tensor) for all ants' actions
        
        prev = start
        for _ in range(self.n):
            actions, log_probs = self.pick_move(prev, visit_mask, require_prob)
            paths_list.append(actions)
            if require_prob:
                log_probs_list.append(log_probs)
                visit_mask = visit_mask.clone()
            prev = actions
            visit_mask[torch.arange(self.n_ants), actions] = 0
            
        if require_prob:
            return torch.stack(paths_list), torch.stack(log_probs_list)
        else:
            return torch.stack(paths_list)
        
    def pick_move(self, prev, mask, require_prob):
        '''
        Args:
            prev: tensor with shape (n_ants,), previous nodes for all ants
            mask: bool tensor with shape (n_ants, p_size), masks (0) for the visited cities
        '''
        pheromone = self.pheromone[prev] # shape: (n_ants, p_size)
        heuristic = self.heuristic[prev] # shape: (n_ants, p_size)
        if torch.isnan(pheromone).any():
            pheromone = torch.nan_to_num(pheromone, nan=1e-10)
        if torch.isnan(heuristic).any():
            heuristic = torch.nan_to_num(heuristic, nan=1e-10)

        dist = ((pheromone ** self.alpha) * (heuristic ** self.beta) * mask) + 1e-10
        row_sums = dist.sum(dim=1, keepdim=True)
        zero_sum_mask = row_sums <= 1e-15
        if zero_sum_mask.any():
            dist = torch.where(
                zero_sum_mask,
                mask.float() / mask.sum(dim=1, keepdim=True).clamp(min=1e-10),
                dist
            )
            row_sums = dist.sum(dim=1, keepdim=True)
        dist = dist / row_sums.clamp(min=1e-10)
        dist = torch.nan_to_num(dist, nan=1.0 / dist.size(1))
        dist = dist.clamp(min=1e-10)

        dist = dist / dist.sum(dim=1, keepdim=True)
        dist = Categorical(dist)
        actions = dist.sample() # shape: (n_ants,)
        log_probs = dist.log_prob(actions) if require_prob else None # shape: (n_ants,)
        return actions, log_probs
        
        


if __name__ == '__main__':
    torch.set_printoptions(precision=3,sci_mode=False)
    torch.manual_seed(1234)
    from utils import instance_gen
    _, due_time, weights, processing_time = instance_gen(n=50, device='cpu')
    aco = ACO(due_time, weights, processing_time, n_ants=20, elitist=True, min_max=True)
    for i in range(250):
        cost = aco.run(1)
        print(cost)