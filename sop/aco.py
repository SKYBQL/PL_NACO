import torch
from torch.distributions import Categorical
from net import Net
EPS = 1e-10
from utils import *
class ACO():

    def __init__(self, 
                 distances,
                 prec_cons,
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
        
        self.problem_size = len(distances)
        self.distances  = distances
        self.prec_cons = prec_cons
        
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
            self.max = None

        self.heuristic = 1 / distances if heuristic is None else heuristic
        if pheromone is None:
            self.base_pheromone = torch.ones_like(self.distances)*0.1
            if pheromone_delta is not None:
                self.base_pheromone += pheromone_delta
            self.pheromone = self.base_pheromone.clone()
        else:
            self.base_pheromone = pheromone.clone()
            self.pheromone = pheromone.clone()


        self.shortest_path = None
        self.lowest_cost = float('inf')
        self.top5_solutions = []
        self.all_solutions = []
        self.device = device
    
    def sample(self):
        paths, log_probs = self.gen_path(require_prob=True)
        costs = self.gen_path_costs(paths)
        return paths, costs, log_probs


    def update_pheronome(self, paths, costs, best_cost, best_idx, model=None, pyg_data=None, dynamic_feat=None):
        self.pheromone = self.pheromone * self.decay
        _, pheromone_delta_vec = model(pyg_data, dynamic_feat)
        pheromone_delta_mat = Net.reshape(pyg_data, pheromone_delta_vec)
        self.pheromone += pheromone_delta_mat
        self.pheromone[self.pheromone < 1e-10] = 1e-10

    @torch.no_grad()
    def run(self, n_iterations, model=None, pyg_data=None, edge_to_idx_tensor=None):
        if edge_to_idx_tensor is None:
            edge_to_idx_tensor = build_edge_index_map(pyg_data.edge_index, self.problem_size, self.device)
        n_edges = pyg_data.edge_index.shape[1]
        for _ in range(n_iterations):
            all_solutions = []
            paths = self.gen_path(require_prob=False)
            costs = self.gen_path_costs(paths)
            all_solutions.extend([(paths[:, i], costs[i]) for i in range(self.n_ants)])
            dynamic_feat = encode_all_features(all_solutions, edge_to_idx_tensor, n_edges, self.device)
            best_cost, best_idx = costs.min(dim=0)
            if best_cost < self.lowest_cost:
                self.shortest_path = paths[:, best_idx]
                self.lowest_cost = best_cost
            self.update_pheronome(
                paths, costs, best_cost, best_idx,
                model=model,
                pyg_data=pyg_data,
                dynamic_feat=dynamic_feat
            )
            self.pheromone[self.pheromone < 1e-10] = 1e-10
        return self.lowest_cost
    
    @torch.no_grad()
    def gen_path_costs(self, paths):
        '''
        Args:
            paths: torch tensor with shape (problem_size, n_ants)
        Returns:
                Lengths of paths: torch tensor with shape (n_ants,)
        '''
        assert paths.shape == (self.problem_size, self.n_ants)
        u = paths.T # shape: (n_ants, problem_size)
        v = torch.roll(u, shifts=-1, dims=1)  # shape: (n_ants, problem_size)
        return torch.sum(self.distances[u[:, :-1], v[:, :-1]], dim=1)

    def gen_path(self, require_prob=False):
        '''
        Tour contruction for all ants
        Returns:
            paths: torch tensor with shape (problem_size, n_ants), paths[:, i] is the constructed tour of the ith ant
            log_probs: torch tensor with shape (problem_size, n_ants), log_probs[i, j] is the log_prob of the ith action of the jth ant
        '''
        start = torch.zeros(size=(self.n_ants,), dtype=torch.long, device=self.device)
        prec_cons_ants = self.prec_cons.repeat(self.n_ants, 1, 1)
        
        prec_cons_ants = self.update_prec_cons(prec_cons_ants, start)
        visit_mask = torch.ones(size=(self.n_ants, self.problem_size), device=self.device)
        visit_mask[:, 0] = 0
        prec_mask = (prec_cons_ants == 0).all(dim=-1) # [n_ant, problem_size]
        paths_list = [] # paths_list[i] is the ith move (tensor) for all ants
        paths_list.append(start)
        log_probs_list = [] # log_probs_list[i] is the ith log_prob (tensor) for all ants' actions
        prev = start
        for _ in range(self.problem_size-1):
            actions, log_probs = self.pick_move(prev, visit_mask, prec_mask, require_prob)
            paths_list.append(actions)
            if require_prob:
                log_probs_list.append(log_probs)
            prec_cons_ants = self.update_prec_cons(prec_cons_ants, actions)
            prev = actions
            if require_prob:
                visit_mask = visit_mask.clone()
                prec_mask = prec_mask.clone()
            visit_mask[torch.arange(self.n_ants, device=self.device), actions] = 0
            prec_mask = (prec_cons_ants == 0).all(dim=-1)
        if require_prob:
            return torch.stack(paths_list), torch.stack(log_probs_list)
        else:
            return torch.stack(paths_list)
        
    def pick_move(self, prev, mask1, mask2, require_prob):
        '''
        Args:
            prev: tensor with shape (n_ants,), previous nodes for all ants
            mask: bool tensor with shape (n_ants, p_size), masks (0) for the visited cities
        '''
        pheromone = self.pheromone[prev] # shape: (n_ants, p_size)
        heuristic = self.heuristic[prev] # shape: (n_ants, p_size)
        dist = ((pheromone ** self.alpha) * (heuristic ** self.beta) * mask1 * mask2) # shape: (n_ants, p_size)
        if dist.sum(dim=1).min() <= 0:
            dist = dist + EPS
        dist = dist / dist.sum(dim=1, keepdim=True)
        dist = Categorical(dist)
        actions = dist.sample()
        log_probs = dist.log_prob(actions) if require_prob else None
        return actions, log_probs
    
    def update_prec_cons(self, prec_cons_ants, actions):
        '''
        Args:
            prec_cons_ants: [n_ants, p_size, p_size], [i,j,k] = 1 means:
                for ant i, node k precedes node j and k has yet been visited
            actions: [n_ants, ], the visited nodes for all ants
        '''
        prec_cons_ants[torch.arange(self.n_ants), : , actions] = 0
        return prec_cons_ants

if __name__ == '__main__':
    torch.set_printoptions(precision=3,sci_mode=False)
    from utils import training_instance_gen
    distances, adj, mask = training_instance_gen(5, 'cpu')
    aco = ACO(distances=distances, prec_cons=mask, n_ants=20)
    for i in range(20):
        cost = aco.run(1)
        print(cost)