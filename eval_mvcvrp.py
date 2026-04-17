"""
Evaluation script for Multi-Vehicle Ride-sharing CVRP.

Evaluates RLOR multi-vehicle model on n2s_osm_marl test datasets (pdp_XX.pkl),
and saves results to JSON for later visualization with vis_mvcvrp.py.

Usage:
  python eval_mvcvrp.py \
    --checkpoint runs_mv/<run>/ckpt/XXXX.pt \
    --dataset ../n2s_osm_marl/datasets/pdp_20.pkl \
    --num-pairs 10 --num-vehicles 2 \
    --n-test 1000 --n-traj 50 \
    --output results/mvcvrp_results.json
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from envs.mvcvrp_vector_env import MVCVRPVectorEnv
from envs.mvvrp_data import MVVRPDataset
from models.attention_model_wrapper import Agent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--dataset", type=str, required=True, help="Path to pdp_XX.pkl")
    parser.add_argument("--num-pairs", type=int, default=10)
    parser.add_argument("--num-vehicles", type=int, default=2)
    parser.add_argument("--capacity-limit", type=int, default=40)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--n-traj", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--cuda", action="store_true", default=True)
    parser.add_argument("--greedy", action="store_true", default=True)
    parser.add_argument("--output", type=str, default=None,
        help="Path to save results JSON (default: results/mvcvrp_results_<timestamp>.json)")
    return parser.parse_args()


def evaluate_single_instance(agent, nodes, args, device):
    """
    Evaluate a single instance using multi-trajectory greedy inference.
    
    Returns:
      - best_cost: best total distance across trajectories
      - best_routes: per-vehicle routes for the best trajectory
      - per_vehicle_costs: distances for each vehicle in best solution
    """
    env = MVCVRPVectorEnv(
        num_pairs=args.num_pairs,
        num_vehicles=args.num_vehicles,
        capacity_limit=args.capacity_limit,
        n_traj=args.n_traj,
        use_fixed_data=True,
        fixed_coordinates=nodes,
    )

    obs = env.reset()
    total_rewards = np.zeros(args.n_traj)
    route_history = [[] for _ in range(args.n_traj)]

    for step in range(args.max_steps):
        obs_tensor = {k: torch.tensor(v, device=device) for k, v in obs.items()}
        # Add batch dimension for single instance
        obs_batch = {}
        for k, v in obs_tensor.items():
            if k in ("observations", "depot", "demand"):
                obs_batch[k] = v.unsqueeze(0).float()
            elif k == "action_mask":
                obs_batch[k] = v.unsqueeze(0)
            elif k in ("last_node_idx",):
                obs_batch[k] = v.unsqueeze(0)
            elif k in ("current_load", "capacity_limit"):
                obs_batch[k] = v.unsqueeze(0).float()
            else:
                obs_batch[k] = v.unsqueeze(0)

        # Convert to numpy for stateWrapper compatibility
        obs_np = {k: v.cpu().numpy() for k, v in obs_batch.items()}

        with torch.no_grad():
            action, logits = agent(obs_np)

        if step == 0 and args.greedy:
            pickup_actions = torch.arange(1, args.num_pairs + 1)
            if args.n_traj <= args.num_pairs:
                action = pickup_actions[:args.n_traj].unsqueeze(0)
            else:
                repeated = pickup_actions.repeat((args.n_traj // args.num_pairs) + 1)
                action = repeated[:args.n_traj].unsqueeze(0)

        action_np = action.squeeze(0).cpu().numpy()
        for t in range(args.n_traj):
            route_history[t].append(int(action_np[t]))

        obs, reward, done, info = env.step(action_np)
        total_rewards += reward

        if done.all():
            break

    costs = -total_rewards
    best_traj = np.argmin(costs)
    best_cost = costs[best_traj]

    # Compute per-vehicle costs for best trajectory
    per_vehicle_costs, vehicle_routes = compute_vehicle_routes(
        env.nodes, route_history[best_traj], args.num_pairs, args.num_vehicles
    )

    return best_cost, vehicle_routes, per_vehicle_costs


def compute_vehicle_routes(nodes, route_actions, num_pairs, num_vehicles):
    """
    Parse sequential actions into per-vehicle routes and costs.
    Returns vehicle_costs (array) and vehicle_routes (dict: v -> [node_ids]).
    """
    vehicle_routes = {v: [0] for v in range(num_vehicles)}  # start at depot
    vehicle_costs = np.zeros(num_vehicles)
    current_vehicle = 0

    for action in route_actions:
        if action == 0:
            last_node = vehicle_routes[current_vehicle][-1]
            d = np.linalg.norm(nodes[0] - nodes[last_node])
            vehicle_costs[current_vehicle] += d
            vehicle_routes[current_vehicle].append(0)
            if current_vehicle < num_vehicles - 1:
                current_vehicle += 1
        else:
            last_node = vehicle_routes[current_vehicle][-1]
            d = np.linalg.norm(nodes[action] - nodes[last_node])
            vehicle_costs[current_vehicle] += d
            vehicle_routes[current_vehicle].append(action)

    return vehicle_costs, vehicle_routes


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Load model
    agent = Agent(device=device, name="mvcvrp").to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    agent.load_state_dict(state_dict)
    agent.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    # Load dataset
    dataset = MVVRPDataset(args.dataset, num_pairs=args.num_pairs, num_samples=args.n_test)
    print(f"Loaded {len(dataset)} instances from {args.dataset}")

    # Evaluate all instances
    results_instances = []
    t_start = time.time()

    for idx in range(min(args.n_test, len(dataset))):
        nodes = dataset[idx]
        cost, vehicle_routes, vehicle_costs = evaluate_single_instance(agent, nodes, args, device)

        results_instances.append({
            "instance_id": idx,
            "coordinates": nodes.tolist(),
            "vehicle_routes": [vehicle_routes[v] for v in range(args.num_vehicles)],
            "vehicle_costs": vehicle_costs.tolist(),
            "best_cost": float(cost),
        })

        if (idx + 1) % 100 == 0:
            avg = np.mean([r["best_cost"] for r in results_instances])
            print(f"  [{idx+1}/{args.n_test}] avg_cost={avg:.4f}")

    elapsed = time.time() - t_start
    costs = np.array([r["best_cost"] for r in results_instances])
    all_vehicle_costs = np.array([r["vehicle_costs"] for r in results_instances])

    # Print summary
    print(f"\n=== Evaluation Results ===")
    print(f"  Instances: {len(costs)}")
    print(f"  Mean cost: {costs.mean():.4f}")
    print(f"  Std cost:  {costs.std():.4f}")
    print(f"  Min cost:  {costs.min():.4f}")
    print(f"  Max cost:  {costs.max():.4f}")
    print(f"  Makespan (max vehicle): {all_vehicle_costs.max(axis=1).mean():.4f}")
    print(f"  Per-vehicle avg: {all_vehicle_costs.mean(axis=0)}")
    print(f"  Time: {elapsed:.1f}s ({elapsed/len(costs)*1000:.1f}ms/instance)")

    # Save results to JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output is None:
        os.makedirs("results", exist_ok=True)
        args.output = f"results/mvcvrp_results_{timestamp}.json"
    else:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    results_data = {
        "timestamp": timestamp,
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "num_pairs": args.num_pairs,
        "num_vehicles": args.num_vehicles,
        "capacity_limit": args.capacity_limit,
        "n_traj": args.n_traj,
        "summary": {
            "num_instances": len(costs),
            "mean_cost": float(costs.mean()),
            "std_cost": float(costs.std()),
            "min_cost": float(costs.min()),
            "max_cost": float(costs.max()),
            "mean_makespan": float(all_vehicle_costs.max(axis=1).mean()),
            "per_vehicle_avg": all_vehicle_costs.mean(axis=0).tolist(),
            "eval_time_seconds": round(elapsed, 2),
        },
        "instances": results_instances,
    }

    with open(args.output, 'w') as f:
        json.dump(results_data, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
