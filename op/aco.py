import torch
from torch.distributions import Categorical
import numpy as np
from net import Net
from utils import *
EPS = 1e-10

class ACO():

    def __init__(self,
                 distances,
                 prizes,
                 max_len,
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
                 k_sparse = None,
                 pheromone_delta=None
                 ):
        
        self.n = len(prizes)
        self.distances = distances
        self.prizes = prizes
        self.max_len = max_len
        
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

        if pheromone is None:
            self.base_pheromone_raw = torch.ones_like(distances, device=device) * 0.1
            if pheromone_delta is not None:
                self.base_pheromone_raw += pheromone_delta
            self.pheromone_raw = self.base_pheromone_raw.clone()
        else:
            self.base_pheromone_raw = pheromone.clone()
            self.pheromone_raw = pheromone.clone()

        self.heuristic = self.prizes.unsqueeze(0) / self.distances if heuristic is None else heuristic
        self.device = device
        self.Q = 1.0 / prizes.sum()
        self.alltime_best_sol = None
        self.alltime_best_obj = 0.0
        self.device = device
        self.top5_solutions = []
        self.all_solutions = []
        
        if heuristic is None:
            # print(k_sparse)
            assert k_sparse
            self.sparsify(k_sparse)
        self.add_dummy_node()
        
    # def add_dummy_node(self):
    #     '''
    #     One has to sparsify the graph first before adding dummy node
    #     distance:
    #             [[1e9 , x   , x   , 0  ],
    #             [x   , 1e9 , x   , 0  ],
    #             [x   , x   , 1e9 , 0  ],
    #             [1e10, 1e10, 1e10, 0  ]]
    #     pheromone: [1]
    #     heuristic: [>0]
    #     prizes: [x,x,...,0]
    #     '''
    #     self.prizes = torch.cat((self.prizes, torch.tensor([1e-10], device=self.device)))
    #     distances = torch.cat((self.distances, 1e10 * torch.ones(size=(1, self.n), device=self.device)), dim=0)
    #     self.distances = torch.cat((distances, 1e-10 + torch.zeros(size=(self.n+1, 1), device=self.device)), dim=1)
    #
    #     self.heuristic = torch.cat((self.heuristic, torch.zeros(size=(1, self.n), device=self.device)), dim=0) # cannot reach other nodes from dummy node
    #     self.heuristic = torch.cat((self.heuristic, torch.ones(size=(self.n+1, 1), device=self.device)), dim=1)
    #
    #     self.pheromone = torch.ones_like(self.distances) * 0.1
    #     self.distances[self.distances == 1e-10] = 0
    #     self.prizes[-1] = 0

    def add_dummy_node(self):
        n = self.n
        self.prizes = torch.cat([self.prizes, torch.tensor([0.0], device=self.device)], dim=0)
        dist_row = 1e10 * torch.ones((1, n), device=self.device)
        distances = torch.cat([self.distances, dist_row], dim=0)
        dist_col = torch.cat([self.distances[:, 0:1], torch.tensor([[0.0]], device=self.device)],
                             dim=0)
        self.distances = torch.cat([distances, dist_col], dim=1)
        heu_row = torch.zeros((1, n), device=self.device)
        heuristic = torch.cat([self.heuristic, heu_row], dim=0)
        heu_col = torch.ones((n + 1, 1), device=self.device)
        self.heuristic = torch.cat([heuristic, heu_col], dim=1)
        phero_row = torch.ones((1, n), device=self.device) * 0.1
        pheromone = torch.cat([self.pheromone_raw, phero_row], dim=0)
        phero_col = torch.ones((n + 1, 1), device=self.device) * 0.1
        self.pheromone = torch.cat([pheromone, phero_col], dim=1)
        self.distances[self.distances < 1e-9] = 0.0

    
    @torch.no_grad()
    def sparsify(self, k_sparse):
        '''
        Sparsify the OP graph to obtain the heuristic information
        used for vanilla ACO baselines
        '''
        _, topk_indices = torch.topk(self.distances,
                                        k=k_sparse, # to include the dummy node
                                        dim=1, largest=False)
        edge_index_u = torch.repeat_interleave(
            torch.arange(len(self.distances), device=self.device),
            repeats=k_sparse
            )
        edge_index_v = torch.flatten(topk_indices)
        sparse_distances = torch.ones_like(self.distances) * 1e10
        sparse_distances[edge_index_u, edge_index_v] = self.distances[edge_index_u, edge_index_v]
        self.heuristic = self.prizes.unsqueeze(0) / sparse_distances

    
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
            sols=sols.T
            best_obj, best_idx = objs.max(dim=0)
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
        _, pheromone_delta_vec = model(pyg_data, dynamic_feat)
        pheromone_delta_mat = Net.reshape(pyg_data, pheromone_delta_vec)
        delta_row = torch.zeros((1, self.n), device=self.device)
        phero_delta = torch.cat([pheromone_delta_mat, delta_row], dim=0)
        delta_col = torch.zeros((self.n + 1, 1), device=self.device)
        phero_delta = torch.cat([phero_delta, delta_col], dim=1)
        self.pheromone += phero_delta
        self.pheromone[self.pheromone < 1e-10] = 1e-10
    
    @torch.no_grad()
    def gen_sol_obj(self, solutions):
        '''
        Args:
            solutions: (max_len, n_ants)
        '''
        objs = self.prizes[solutions.T].sum(dim=1)
        return objs

    def gen_sol(self, require_prob=False):
        '''
        Solution contruction for all ants
        '''
        solutions = []
        log_probs_list = []

        solutions = [torch.zeros(size=(self.n_ants,), device=self.device, dtype=torch.int64)]
        mask = torch.ones(size=(self.n_ants, self.n+1), device=self.device)
        done = torch.zeros(size=(self.n_ants,), device=self.device)
        travel_dis = torch.zeros(size=(self.n_ants,), device=self.device)
        cur_node = torch.zeros(size=(self.n_ants,), dtype=torch.int64, device=self.device)
        
        mask = self.update_mask(travel_dis, cur_node, mask)
        done = self.check_done(mask)
        # construction
        while not done:
            nxt_node, log_prob = self.pick_node(mask, cur_node, require_prob) # pick action
            # update solution and log_probs
            solutions.append(nxt_node) 
            log_probs_list.append(log_prob)
            # update travel_dis, cur_node and mask
            travel_dis += self.distances[cur_node, nxt_node]
            cur_node = nxt_node
            if require_prob:
                mask = mask.clone()
            mask = self.update_mask(travel_dis, cur_node, mask)
            # check done
            done = self.check_done(mask)
        if require_prob:
            return torch.stack(solutions), torch.stack(log_probs_list)  # shape: [n_ant, max_seq_len]
        else:
            return torch.stack(solutions)
    
    def pick_node(self, mask, cur_node, require_prob):
        pheromone = self.pheromone[cur_node]
        heuristic = self.heuristic[cur_node]
        dist = ((pheromone ** self.alpha) * (heuristic ** self.beta) * mask)
        if dist.sum(dim=1).min() <= 0:
            dist = dist + EPS
        dist = dist / dist.sum(dim=1, keepdim=True)
        dist = Categorical(dist)
        item = dist.sample()
        log_prob = dist.log_prob(item) if require_prob else None
        return item, log_prob
    
    def update_mask(self, travel_dis, cur_node, mask):
        '''
        Args:
            travel_dis: (n_ants,)
            cur_node: (n_ants,)
            mask: (n_ants, n+1)
        '''
        mask[torch.arange(self.n_ants), cur_node] = 0

        for ant_id in range(self.n_ants):
            if cur_node[ant_id] != self.n: # if not at dummy node
                _mask = mask[ant_id]
                candidates = torch.nonzero(_mask).squeeze()
                # after going to candidate node from cur_node, can it return to depot?
                trails = travel_dis[ant_id] + self.distances[cur_node[ant_id], candidates] + self.distances[candidates, 0]
                fail_idx = candidates[trails > self.max_len]
                _mask[fail_idx] = 0
                
        mask[:, -1] = 0 # mask the dummy node for all ants
        go2dummy = (mask[:, :-1] == 0).all(dim=1) # unmask the dummy node for these ants
        mask[go2dummy, -1] = 1
        return mask
    
    def check_done(self, mask):
        # is all masked ?
        return (mask[:, :-1] == 0).all()
        

if __name__ == '__main__':
    import time
    torch.set_printoptions(precision=4,sci_mode=False)
    from utils import *
    device = 'cuda:0'
    coor = torch.rand(size=(100, 2), device=device)
    prizes, max_len = gen_prizes(coor), 9
    distances = gen_distance_matrix(coor)
    aco = ACO(distances=distances, prizes=prizes, max_len=max_len, n_ants=20, k_sparse=5, device=device)
    start = time.time()
    for i in range(100):
        obj, sol = aco.run(1)
        print(obj)
    print(time.time() - start)