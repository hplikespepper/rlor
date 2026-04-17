"""
Data loading for Multi-Vehicle PDP, compatible with n2s_osm_marl dataset format.

n2s_osm_marl dataset format (pdp_XX.pkl):
  Each instance: (depot, loc) where
    - depot: [2] coordinates
    - loc: [size, 2] where size = 2*num_pairs
      - loc[:num_pairs] = pickup coordinates
      - loc[num_pairs:] = dropoff coordinates

RLOR environment node layout:
  - Node 0: depot
  - Nodes 1..num_pairs: pickups
  - Nodes num_pairs+1..2*num_pairs: dropoffs
"""

import os
import pickle
import numpy as np


def load_n2s_dataset(filepath, num_samples=None, offset=0):
    """
    Load dataset from n2s_osm_marl pickle file.
    
    Returns list of dicts with keys:
      - 'depot': [2] numpy array
      - 'loc': [2*num_pairs, 2] numpy array (pickups then dropoffs)
    """
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    if num_samples is not None:
        data = data[offset:offset + num_samples]
    
    instances = []
    for item in data:
        depot, loc, *rest = item
        grid_size = 1
        if len(rest) >= 3:
            _, _, grid_size = rest
        
        instances.append({
            'depot': np.array(depot, dtype=np.float32) / grid_size,
            'loc': np.array(loc, dtype=np.float32) / grid_size,
        })
    
    return instances


def instance_to_env_nodes(instance, num_pairs):
    """
    Convert a dataset instance to the environment node format.
    
    Returns: nodes array of shape [1 + 2*num_pairs, 2]
      - nodes[0] = depot
      - nodes[1:num_pairs+1] = pickups
      - nodes[num_pairs+1:] = dropoffs
    """
    depot = instance['depot'].reshape(1, 2)
    loc = instance['loc']  # [2*num_pairs, 2]
    
    pickups = loc[:num_pairs]    # [num_pairs, 2]
    dropoffs = loc[num_pairs:]   # [num_pairs, 2]
    
    return np.vstack((depot, pickups, dropoffs)).astype(np.float32)


class MVVRPDataset:
    """Dataset manager for multi-vehicle VRP instances."""
    
    def __init__(self, filepath, num_pairs=10, num_samples=None, offset=0):
        self.filepath = filepath
        self.num_pairs = num_pairs
        self.instances = load_n2s_dataset(filepath, num_samples, offset)
        self.env_nodes = [
            instance_to_env_nodes(inst, num_pairs)
            for inst in self.instances
        ]
    
    def __len__(self):
        return len(self.env_nodes)
    
    def __getitem__(self, idx):
        return self.env_nodes[idx]
