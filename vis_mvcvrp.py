#!/usr/bin/env python3
"""
MVCVRP Solution Visualization Script

Reads saved results JSON from eval_mvcvrp.py and visualizes multi-vehicle
ride-sharing CVRP solutions. Style matches n2s_osm_marl/vis_mvpdtsp.py.

Usage:
    python vis_mvcvrp.py --results_file results/mvcvrp_results_XXXX.json --instance_id 0
    python vis_mvcvrp.py  # auto-loads latest results file
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


def load_latest_results(results_dir="results"):
    """Load the latest MVCVRP results file from the results directory."""
    if not os.path.exists(results_dir):
        raise FileNotFoundError(f"Results directory '{results_dir}' not found!")

    json_files = list(Path(results_dir).glob("mvcvrp_results_*.json"))
    if not json_files:
        raise FileNotFoundError(f"No MVCVRP results files found in '{results_dir}'!")

    latest_file = max(json_files, key=os.path.getctime)
    print(f"Loading results from: {latest_file}")

    with open(latest_file, 'r') as f:
        return json.load(f), str(latest_file)


def plot_mvcvrp_solution(coordinates, vehicle_routes,
                         instance_id=0, total_cost=None,
                         vehicle_costs=None, save_path=None):
    """
    Visualize MVCVRP solution with multiple vehicles.

    RLOR node layout:
      - Node 0: shared depot
      - Nodes 1..num_pairs: pickup points
      - Nodes num_pairs+1..2*num_pairs: dropoff points
    """
    plt.figure(figsize=(16, 12))

    coordinates = np.array(coordinates)
    total_nodes = len(coordinates)
    num_vehicles = len(vehicle_routes)
    num_pairs = (total_nodes - 1) // 2  # 1 shared depot
    pickup_start = 1
    delivery_start = 1 + num_pairs

    depot_coord = coordinates[0]
    pickup_coords = coordinates[pickup_start:delivery_start]
    delivery_coords = coordinates[delivery_start:]

    # --- Plot depot ---
    plt.scatter(depot_coord[0], depot_coord[1], c='red', s=350, marker='s',
                label='Depot', zorder=10, edgecolors='black', linewidth=2)
    plt.text(depot_coord[0], depot_coord[1], 'D', ha='center', va='center',
             fontsize=11, fontweight='bold', color='white')

    # --- Plot pickup points ---
    for i, coord in enumerate(pickup_coords):
        node_id = i + pickup_start
        plt.scatter(coord[0], coord[1], c='blue', s=200, marker='o',
                    zorder=5, edgecolors='black', linewidth=1.5, alpha=0.8)
        plt.text(coord[0], coord[1] + 0.025, f'P{i+1}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='white')
        plt.text(coord[0], coord[1] - 0.035, str(node_id), ha='center', va='top',
                 fontsize=9, fontweight='bold', color='blue')

    # --- Plot delivery points ---
    for i, coord in enumerate(delivery_coords):
        node_id = i + delivery_start
        plt.scatter(coord[0], coord[1], c='darkviolet', s=200, marker='^',
                    zorder=5, edgecolors='black', linewidth=1.5, alpha=0.8)
        plt.text(coord[0], coord[1] + 0.025, f'D{i+1}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='white')
        plt.text(coord[0], coord[1] - 0.035, str(node_id), ha='center', va='top',
                 fontsize=9, fontweight='bold', color='darkviolet')

    # --- Draw pickup-delivery pair connections (dashed) ---
    for i in range(len(pickup_coords)):
        plt.plot([pickup_coords[i][0], delivery_coords[i][0]],
                 [pickup_coords[i][1], delivery_coords[i][1]],
                 'gray', linestyle='--', alpha=0.3, linewidth=1, zorder=1)

    # --- Plot vehicle routes ---
    colors = ['green', 'darkorange', 'dodgerblue', 'crimson', 'goldenrod', 'purple']

    def plot_vehicle_route(path, color, vehicle_name, zorder_base):
        if not path or len(path) < 2:
            print(f"Warning: {vehicle_name} has empty or trivial path")
            return

        print(f"\n{vehicle_name} route:")
        for i, node_id in enumerate(path):
            if node_id == 0:
                node_type = "Depot"
            elif pickup_start <= node_id < delivery_start:
                node_type = f"Pickup P{node_id - pickup_start + 1}"
            else:
                node_type = f"Delivery D{node_id - delivery_start + 1}"
            print(f"  Step {i+1}: Node {node_id} ({node_type})")

        for i in range(len(path) - 1):
            n1, n2 = path[i], path[i + 1]
            if n1 >= len(coordinates) or n2 >= len(coordinates):
                continue
            start = coordinates[n1]
            end = coordinates[n2]
            dx = end[0] - start[0]
            dy = end[1] - start[1]

            plt.plot([start[0], end[0]], [start[1], end[1]],
                     color=color, linewidth=3, alpha=0.7, zorder=zorder_base)

            if dx != 0 or dy != 0:
                mid_x = start[0] + 0.7 * dx
                mid_y = start[1] + 0.7 * dy
                plt.arrow(mid_x - 0.1 * dx, mid_y - 0.1 * dy, 0.1 * dx, 0.1 * dy,
                          head_width=0.02, head_length=0.02, fc=color, ec=color,
                          alpha=0.9, zorder=zorder_base + 1)

            step_x = start[0] + 0.3 * dx
            step_y = start[1] + 0.3 * dy
            plt.text(step_x, step_y, str(i + 1), ha='center', va='center',
                     fontsize=9, fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor='white',
                               alpha=0.85, edgecolor=color, linewidth=2))

    print("\n" + "=" * 60)
    for v, path in enumerate(vehicle_routes):
        color = colors[v % len(colors)]
        plot_vehicle_route(path, color, f"Vehicle {v}", 3 + v * 2)
        print("=" * 60)

    # --- Legend ---
    depot_patch = mpatches.Patch(color='red', label='Depot')
    pickup_patch = mpatches.Patch(color='blue', label='Pickup Points')
    delivery_patch = mpatches.Patch(color='darkviolet', label='Delivery Points')
    vehicle_patches = []
    for v in range(num_vehicles):
        c = colors[v % len(colors)]
        if vehicle_costs is not None:
            label = f'Vehicle {v} (cost={vehicle_costs[v]:.4f})'
        else:
            label = f'Vehicle {v} Route'
        vehicle_patches.append(mpatches.Patch(color=c, label=label))
    connection_patch = mpatches.Patch(color='gray', label='P-D Pairs', alpha=0.3)

    plt.legend(handles=[depot_patch, pickup_patch, delivery_patch,
                        *vehicle_patches, connection_patch],
               loc='upper right', fontsize=12, framealpha=0.9)

    # --- Title ---
    title = f"MVCVRP Solution - Instance {instance_id}"
    if total_cost is not None:
        title += f"\nTotal Cost: {total_cost:.6f}"
    plt.title(title, fontsize=16, fontweight='bold', pad=20)

    plt.xlabel('X Coordinate', fontsize=14)
    plt.ylabel('Y Coordinate', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')

    # --- Route text at bottom ---
    route_lines = [f"Vehicle {v}: {' → '.join(map(str, vehicle_routes[v]))}"
                   for v in range(num_vehicles)]
    route_text = "\n".join(route_lines)
    plt.figtext(0.5, 0.02, route_text, ha='center', fontsize=9,
                bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8),
                wrap=True)

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nVisualization saved to: {save_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize MVCVRP solution')
    parser.add_argument('--results_file', type=str, default=None,
                        help='Path to results JSON (default: latest in results/)')
    parser.add_argument('--instance_id', type=int, default=None,
                        help='Single instance to visualize (default: first 3)')
    parser.add_argument('--instance_ids', type=int, nargs='+', default=None,
                        help='Multiple instances to visualize')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory to save images (default: results/)')
    args = parser.parse_args()

    # Load results
    if args.results_file:
        print(f"Loading results from: {args.results_file}")
        with open(args.results_file, 'r') as f:
            results_data = json.load(f)
        results_file = args.results_file
    else:
        results_data, results_file = load_latest_results()

    num_instances = len(results_data['instances'])
    print(f"Found {num_instances} instances")
    if 'summary' in results_data:
        s = results_data['summary']
        print(f"  Mean cost: {s['mean_cost']:.4f}, Std: {s['std_cost']:.4f}")

    # Determine which instances to visualize
    if args.instance_id is not None:
        ids = [args.instance_id]
    elif args.instance_ids is not None:
        ids = args.instance_ids
    else:
        ids = list(range(min(3, num_instances)))

    save_dir = args.save_dir or os.path.dirname(results_file) or "results"

    for inst_id in ids:
        if inst_id >= num_instances:
            print(f"Skipping instance {inst_id} (only {num_instances} available)")
            continue

        instance = results_data['instances'][inst_id]
        coordinates = instance['coordinates']
        vehicle_routes = instance['vehicle_routes']
        total_cost = instance.get('best_cost')
        vehicle_costs = instance.get('vehicle_costs')

        print(f"\n{'=' * 70}")
        print(f"Visualizing Instance {inst_id}:")
        print(f"{'=' * 70}")
        if total_cost is not None:
            print(f"Total Cost: {total_cost:.6f}")
        for v, route in enumerate(vehicle_routes):
            cost_str = f" (cost={vehicle_costs[v]:.4f})" if vehicle_costs else ""
            print(f"Vehicle {v} visits {len(route)} nodes{cost_str}: {route}")

        timestamp = results_data.get('timestamp', 'unknown')
        save_path = os.path.join(save_dir,
                                 f"mvcvrp_vis_instance_{inst_id}_{timestamp}.png")

        plot_mvcvrp_solution(
            coordinates,
            vehicle_routes,
            inst_id,
            total_cost,
            vehicle_costs,
            save_path,
        )


if __name__ == "__main__":
    main()
