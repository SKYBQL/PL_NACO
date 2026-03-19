import torch
from torch.distributions import Categorical
import numpy as np
from net import Net
from utils import *
EPS = 1e-10

class ACO():

    def __init__(self,  # constraints are set to n//2 after norm
                 prize,  # shape [n,]
                 weight, # shape [n, m]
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

        self.n = prize.size(0)
        self.m = weight.size(1)
        
        self.prize = prize
        self.weight = weight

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
            self.max = 20
        
        if pheromone is None:
            self.base_pheromone_raw = torch.ones(size=(self.n, self.n), device=device)*0.1
            if pheromone_delta is not None:
                self.base_pheromone_raw += pheromone_delta
            self.pheromone_raw = self.base_pheromone_raw.clone()
        else:
            self.base_pheromone_raw = pheromone.clone()
            self.pheromone_raw = pheromone.clone()

        # Fidanova S. Hybrid ant colony optimization algorithm for multiple knapsack problem
        self.heuristic = (prize / self.weight.sum(dim=1)).unsqueeze(0).repeat(self.n, 1) if heuristic is None else heuristic
        # Leguizamon G, Michalewicz Z. A New Version of Ant System for Subset Problems
        self.Q = 1/self.prize.sum()


        self.alltime_best_sol = None
        self.alltime_best_obj = 0
        self.device = device
        self.add_dummy_node()
        self.top5_solutions = []
        self.all_solutions = []

        
    # def add_dummy_node(self):
    #     self.prize = torch.cat((self.prize, torch.tensor([0.], device=self.device))) # (n+1,)
    #     self.weight = torch.cat((self.weight, torch.zeros((1, self.m), device=self.device)), dim=0) # (n+1, m)
    #     heu_added_row = torch.cat((self.heuristic, torch.zeros((1, self.n), device=self.device)), dim=0) # (n+1, n)
    #     self.heuristic = torch.cat((heu_added_row, 1e-10*torch.ones((self.n+1, 1), device=self.device)), dim=1)

    def add_dummy_node(self):
        n = self.n
        self.prize = torch.cat([self.prize, torch.tensor([0.0], device=self.device)], dim=0)
        self.weight = torch.cat([self.weight, torch.zeros((1, self.m), device=self.device)], dim=0)
        self.heuristic = torch.cat([
            torch.cat([self.heuristic, torch.ones(n, 1, device=self.device)], dim=1),
            torch.cat([torch.zeros(1, n, device=self.device), torch.tensor([[1.0]], device=self.device)], dim=1)
        ], dim=0)
        self.pheromone = torch.cat([
            torch.cat([self.pheromone_raw, torch.full((n, 1), 0.1, device=self.device)], dim=1),
            torch.cat([torch.full((1, n), 0.1, device=self.device), torch.tensor([[0.1]], device=self.device)], dim=1)
        ], dim=0)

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
            sols = self.gen_sol(require_prob=False) # (n_ants, max_horizon)
            objs = self.gen_sol_obj(sols)             # (n_ants,)
            all_solutions.extend([(sols.T[i], objs[i]) for i in range(self.n_ants)])
            dynamic_feat = encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, self.device)
            best_obj, best_idx = objs.max(dim=0)
            sols = sols.T
            if best_obj > self.alltime_best_obj:
                self.alltime_best_obj = best_obj
                self.alltime_best_sol = sols[best_idx]
            self.update_pheronome(
                sols, objs, best_obj, best_idx,
                model=model,
                pyg_data=pyg_data,
                dynamic_feat=dynamic_feat
            )
        return self.alltime_best_obj, self.alltime_best_sol

    def update_pheronome(self, sols, objs, best_obj, best_idx, model=None, pyg_data=None, dynamic_feat=None):
        self.pheromone = self.pheromone * self.decay
        best_sol= sols[best_idx]
        valid_edges = (best_sol[:-1] != self.n) & (torch.roll(best_sol, shifts=-1)[:-1] != self.n)
        u = best_sol[:-1][valid_edges]
        v = torch.roll(best_sol, shifts=-1)[:-1][valid_edges]
        if len(u) > 0:
            self.pheromone[u, v] += self.Q * best_obj
        _, pheromone_delta_vec = model(pyg_data, dynamic_feat)
        pheromone_delta_mat = Net.reshape(pyg_data, pheromone_delta_vec)
        delta_row = torch.zeros((1, self.n), device=self.device)
        phero_delta = torch.cat([pheromone_delta_mat, delta_row], dim=0)
        delta_col = torch.zeros((self.n + 1, 1), device=self.device)
        phero_delta = torch.cat([phero_delta, delta_col], dim=1)

        self.pheromone += phero_delta

        # self.pheromone = torch.clamp(self.pheromone, min=1e-10, max=10.0)
        self.pheromone[self.pheromone < 1e-10] = 1e-10

    @torch.no_grad()
    def gen_sol_obj(self, solutions):
        '''
        Args:
            solutions: (n_ants, max_horizon)
        Return:
            obj: (n_ants,)
        '''
        return self.prize[solutions.T].sum(dim=1) # (n_ants,)

    def gen_sol(self, require_prob=False):
        '''
        Solution contruction for all ants
        '''
        log_probs_list = []

        items = torch.randint(low=0, high=self.n, size=(self.n_ants,), device=self.device)
        solutions = [items]
        
        knapsack = torch.zeros(size=(self.n_ants, self.m), device=self.device)  # used capacity
        mask = torch.ones(size=(self.n_ants, self.n+1), device=self.device)

        dummy_mask = torch.ones(size=(self.n_ants, self.n+1), device=self.device)
        dummy_mask[:, -1] = 0
        
        mask, knapsack = self.update_knapsack(mask, knapsack, items)
        dummy_mask = self.update_dummy_state(mask, dummy_mask)
        done = self.check_done(mask)
        while not done:
            items, log_probs = self.pick_item(items, mask, dummy_mask, require_prob)
            solutions.append(items)
            log_probs_list.append(log_probs)
            if require_prob:
                mask = mask.clone()
                dummy_mask = dummy_mask.clone()
            mask, knapsack = self.update_knapsack(mask, knapsack, items)
            dummy_mask = self.update_dummy_state(mask, dummy_mask)
            done = self.check_done(mask)
        if require_prob:
            return torch.stack(solutions), torch.stack(log_probs_list)  # shape: [max_horizon, n_ants]
        else:
            return torch.stack(solutions)
    
    def pick_item(self, items, mask, dummy_mask, require_prob):
        phe = self.pheromone[items]
        heu = self.heuristic[items]
        dist = ((phe ** self.alpha) * (heu ** self.beta) * mask * dummy_mask) # (n_ants, n+1)
        if dist.sum(dim=1).min() <= 0:
            dist = dist + EPS
        dist = dist / dist.sum(dim=1, keepdim=True)
        dist = Categorical(dist)
        item = dist.sample()
        log_prob = dist.log_prob(item) if require_prob else None
        return item, log_prob # (n_ants,)
    
    def check_done(self, mask):
        # is mask all zero except for the dummy node?
        return (mask[:, :-1] == 0).all()
    
    def update_dummy_state(self, mask, dummy_mask):
        finished = (mask[: ,:-1] == 0).all(dim=1)
        dummy_mask[finished] = 1
        return dummy_mask
    
    def update_knapsack(self, mask, knapsack, new_item):
        '''
        Args:
            mask: (n_ants, n+1)
            knapsack: (n_ants, m)
            new_item: (n_ants)
        '''
        if new_item is not None:
            mask[torch.arange(self.n_ants), new_item] = 0
            knapsack += self.weight[new_item] # (n_ants, m)
        for ant_idx in range(self.n_ants):
            candidates = torch.nonzero(mask[ant_idx]) # (x, 1)
            if len(candidates) > 1:
                candidates.squeeze_()
                test_knapsack = knapsack[ant_idx].unsqueeze(0).repeat(len(candidates), 1) # (x, m)
                new_knapsack = test_knapsack + self.weight[candidates] # (x, m)
                infeasible_idx = candidates[(new_knapsack > self.n // 2).any(dim=1)]
                mask[ant_idx, infeasible_idx] = 0
        mask[:, -1] = 1
        return mask, knapsack

if __name__ == '__main__':
    torch.set_printoptions(precision=3,sci_mode=False)
    torch.manual_seed(1234)
    from utils import gen_instance
    prize, weight = gen_instance(100, 5, 'cpu') 
    aco = ACO(prize=prize, weight=weight, n_ants=10)
    for i in range(200):
        obj, sol = aco.run(1)
        print(obj)
        print(sol)
    print(aco.pheromone)