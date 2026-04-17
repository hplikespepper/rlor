"""
Multi-Vehicle Ride-sharing CVRP Environment

Node layout:
  - Node 0: depot (shared by all vehicles)
  - Nodes 1..num_pairs: pickup points
  - Nodes num_pairs+1..2*num_pairs: dropoff points

Vehicle switching:
  - Vehicles are activated sequentially (0, 1, ..., K-1)
  - When a vehicle returns to depot (action=0), the next vehicle becomes active
  - The last vehicle cannot return to depot until all pairs are served

Compatible with n2s_osm_marl dataset format (pdp_XX.pkl).
"""

import gym
import numpy as np
from gym import spaces


def assign_env_config(self, kwargs):
    for key, value in kwargs.items():
        setattr(self, key, value)


def dist(loc1, loc2):
    return ((loc1[:, 0] - loc2[:, 0])**2 + (loc1[:, 1] - loc2[:, 1])**2)**0.5


class MVCVRPVectorEnv(gym.Env):
    def __init__(self, *args, **kwargs):
        # Problem configuration
        self.num_pairs = 10          # number of pickup-delivery pairs
        self.num_vehicles = 2        # number of vehicles
        self.capacity_limit = 40     # max load per vehicle
        self.n_traj = 50             # POMO trajectories
        self.makespan_weight = 1.0   # weight for makespan penalty
        self.eval_data = False
        self.eval_data_idx = 0

        # Fixed data support (for evaluation)
        self.use_fixed_data = False
        self.fixed_coordinates = None

        assign_env_config(self, kwargs)

        if hasattr(self, 'fixed_coordinates') and self.fixed_coordinates is not None:
            self.use_fixed_data = True
            self.fixed_coordinates = np.array(self.fixed_coordinates)

        # Total nodes = 1 depot + num_pairs pickups + num_pairs dropoffs
        self.total_nodes = 1 + 2 * self.num_pairs

        # Observation space (compatible with existing VRPEmbedding)
        obs_dict = {
            "observations": spaces.Box(low=0, high=1, shape=(self.total_nodes - 1, 2)),
            "depot": spaces.Box(low=0, high=1, shape=(2,)),
            "demand": spaces.Box(low=-1, high=1, shape=(self.total_nodes - 1,)),
            "action_mask": spaces.MultiBinary([self.n_traj, self.total_nodes]),
            "last_node_idx": spaces.MultiDiscrete([self.total_nodes] * self.n_traj),
            "current_load": spaces.Box(low=0, high=self.capacity_limit, shape=(self.n_traj,)),
            "capacity_limit": spaces.Box(low=0, high=self.capacity_limit, shape=(self.n_traj,)),
            "vehicle_progress": spaces.Box(low=0, high=1, shape=(self.n_traj,)),
        }
        self.observation_space = spaces.Dict(obs_dict)
        self.action_space = spaces.MultiDiscrete([self.total_nodes] * self.n_traj)
        self.reward_space = None

        self.reset()

    def seed(self, seed):
        np.random.seed(seed)

    def cost(self, loc1, loc2):
        return dist(loc1, loc2)

    def is_all_pairs_served(self):
        """Check if all pickup AND dropoff nodes have been visited."""
        return self.visited[:, 1:].all(axis=1)

    def _update_mask(self):
        mask = np.zeros((self.n_traj, self.total_nodes), dtype=bool)

        # --- Pickup nodes (indices 1..num_pairs) ---
        for i in range(1, self.num_pairs + 1):
            # Pickup not visited, load < capacity
            mask[:, i] = (~self.visited[:, i]) & (self.load < self.capacity_limit)

        # --- Dropoff nodes (indices num_pairs+1..2*num_pairs) ---
        for i in range(1, self.num_pairs + 1):
            dropoff_idx = i + self.num_pairs
            # Dropoff not visited AND its pickup was visited by current vehicle
            mask[:, dropoff_idx] = (
                (~self.visited[:, dropoff_idx]) &
                (self.pickup_vehicle[:, i - 1] == self.current_vehicle)
            )

        # --- Depot (index 0) ---
        is_last_vehicle = (self.current_vehicle == self.num_vehicles - 1)
        all_served = self.is_all_pairs_served()
        has_pending_delivery = np.zeros(self.n_traj, dtype=bool)
        for i in range(self.num_pairs):
            has_pending_delivery |= (
                (self.pickup_vehicle[:, i] == self.current_vehicle) &
                (~self.visited[:, self.num_pairs + 1 + i])
            )

        # Non-last vehicles: can return to depot when no pending deliveries
        # and have visited at least one node beyond depot
        has_visited_nodes = np.any(
            self.visited[:, 1:] &
            (self.node_vehicle[:, 1:] == self.current_vehicle[:, None]),
            axis=1
        )
        can_return_nonlast = (~is_last_vehicle) & (~has_pending_delivery) & has_visited_nodes

        # Last vehicle: can return to depot only when all pairs served
        can_return_last = is_last_vehicle & all_served & (~has_pending_delivery)

        # Also allow depot if this vehicle hasn't picked up anything yet and
        # it's not the last vehicle (skip this vehicle)
        can_skip = (~is_last_vehicle) & (~has_visited_nodes) & (self.num_steps > 0)

        mask[:, 0] = can_return_nonlast | can_return_last | can_skip

        # Ensure at least one valid action
        no_valid = ~mask.any(axis=1)
        if no_valid.any():
            mask[no_valid, 0] = True

        return mask

    def _update_state(self):
        # Normalize current vehicle index to [0, 1] so the model knows which trip it is on
        vehicle_progress = self.current_vehicle.astype(np.float32) / max(self.num_vehicles - 1, 1)
        obs = {
            "observations": self.nodes[1:],       # exclude depot
            "depot": self.nodes[0],
            "action_mask": self._update_mask(),
            "demand": self.demands,
            "last_node_idx": self.last,
            "current_load": self.load,
            "capacity_limit": np.full((self.n_traj,), self.capacity_limit, dtype=np.float32),
            "vehicle_progress": vehicle_progress,  # [n_traj] in [0,1]: which trip/vehicle is active
        }
        return obs

    def _go_to(self, destin):
        destin = np.array(destin)

        dest_coord = self.nodes[destin]
        current_coord = self.nodes[self.last]
        d = self.cost(dest_coord, current_coord)

        # Makespan reward shaping: track per-vehicle distance
        old_makespan = self.vehicle_distance.max(axis=1)
        traj_range = np.arange(self.n_traj)
        self.vehicle_distance[traj_range, self.current_vehicle] += d
        new_makespan = self.vehicle_distance.max(axis=1)
        delta_makespan = new_makespan - old_makespan

        self.last = destin.copy()

        # --- Handle depot visits (vehicle switching) ---
        depot_mask = (destin == 0)
        if depot_mask.any():
            # For trajectories going to depot with non-last vehicle: switch vehicle
            switch_mask = depot_mask & (self.current_vehicle < self.num_vehicles - 1)
            self.current_vehicle[switch_mask] += 1
            self.load[depot_mask] = 0.0

        # --- Handle pickup visits ---
        pickup_mask = (destin >= 1) & (destin <= self.num_pairs)
        if pickup_mask.any():
            self.load[pickup_mask] += 1.0
            # Record which vehicle picked up this customer
            pickup_indices = destin[pickup_mask] - 1  # 0-indexed pair
            traj_indices = np.where(pickup_mask)[0]
            self.pickup_vehicle[traj_indices, pickup_indices] = self.current_vehicle[pickup_mask]
            self.node_vehicle[traj_indices, destin[pickup_mask]] = self.current_vehicle[pickup_mask]

        # --- Handle dropoff visits ---
        dropoff_mask = (destin > self.num_pairs)
        if dropoff_mask.any():
            self.load[dropoff_mask] -= 1.0
            traj_indices = np.where(dropoff_mask)[0]
            self.node_vehicle[traj_indices, destin[dropoff_mask]] = self.current_vehicle[dropoff_mask]

        # Mark visited
        self.visited[np.arange(self.n_traj), destin] = True

        # reward = -distance - makespan_weight * delta_makespan
        # Total return = -(total_distance + makespan_weight * final_makespan)
        self.reward = -d - self.makespan_weight * delta_makespan

    def _generate_data(self):
        if self.use_fixed_data:
            self.nodes = self.fixed_coordinates.copy()
            expected = 1 + 2 * self.num_pairs
            if len(self.nodes) != expected:
                raise ValueError(f"Expected {expected} nodes, got {len(self.nodes)}")
        else:
            depot = np.random.rand(1, 2)
            pickups = np.random.rand(self.num_pairs, 2)
            dropoffs = np.random.rand(self.num_pairs, 2)
            self.nodes = np.vstack((depot, pickups, dropoffs))

        self.demands = np.concatenate([
            np.ones(self.num_pairs),      # pickup: +1
            -np.ones(self.num_pairs)      # dropoff: -1
        ])

        # State arrays
        self.visited = np.zeros((self.n_traj, self.total_nodes), dtype=bool)
        self.last = np.zeros(self.n_traj, dtype=int)
        self.load = np.zeros(self.n_traj, dtype=float)
        self.current_vehicle = np.zeros(self.n_traj, dtype=int)
        # Track which vehicle picked up each pair (-1 = not picked)
        self.pickup_vehicle = np.full((self.n_traj, self.num_pairs), -1, dtype=int)
        # Track which vehicle visited each node (-1 = not visited)
        self.node_vehicle = np.full((self.n_traj, self.total_nodes), -1, dtype=int)
        # Per-vehicle cumulative distance for makespan computation
        self.vehicle_distance = np.zeros((self.n_traj, self.num_vehicles), dtype=float)

    def reset(self):
        self.num_steps = 0
        self._generate_data()
        self.state = self._update_state()
        self.done = np.zeros(self.n_traj, dtype=bool)
        self.info = {}
        return self.state

    def step(self, action):
        self._go_to(action)
        self.num_steps += 1
        self.state = self._update_state()

        # Done: action=depot AND last vehicle AND all pairs served
        is_last_vehicle = (self.current_vehicle == self.num_vehicles - 1)
        # After _go_to with depot action, vehicle was already incremented for non-last
        # So if current_vehicle is now the max, it could be the last vehicle finishing
        # We check: went to depot, all served, and was last vehicle before switching
        self.done = (action == 0) & self.is_all_pairs_served() & is_last_vehicle

        return self.state, self.reward, self.done, self.info

    def get_route_info(self, traj_idx=0):
        """Extract per-vehicle routes for visualization (after episode ends)."""
        routes = {}
        for v in range(self.num_vehicles):
            route_nodes = np.where(self.node_vehicle[traj_idx] == v)[0]
            routes[v] = route_nodes.tolist()
        return routes
