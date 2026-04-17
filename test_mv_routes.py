"""
测试方案1：验证两辆车都有行驶路线（未训练的随机权重模型）
"""
import numpy as np
import gym
import torch

gym.envs.register(id='mvcvrp-v0', entry_point='envs.mvcvrp_vector_env:MVCVRPVectorEnv')

from models.attention_model_wrapper import Agent

# ---- 环境配置 ----
NUM_PAIRS = 5
NUM_VEHICLES = 2
N_TRAJ = 8

env = gym.make('mvcvrp-v0', num_pairs=NUM_PAIRS, num_vehicles=NUM_VEHICLES, n_traj=N_TRAJ)
obs = env.reset()

print("=== 环境观测键:", sorted(obs.keys()))
print(f"vehicle_progress (初始应全为0): {obs['vehicle_progress']}")

# ---- 模型 ----
agent = Agent(device='cpu', name='mvcvrp')
print(f"\ncontext_dim = {agent.backbone.embedding.context_dim}  "
      f"(期望 130 = 128 + 2, 其中+2 = remaining_cap + vehicle_progress)")

# ---- 运行完整 episode ----
total_reward = np.zeros(N_TRAJ)
route_history = [[] for _ in range(N_TRAJ)]

for step in range(300):
    obs_batch = {}
    for k, v in obs.items():
        t = torch.tensor(v)
        if k == 'action_mask':
            obs_batch[k] = t.unsqueeze(0)
        elif k == 'last_node_idx':
            obs_batch[k] = t.unsqueeze(0).long()
        else:
            obs_batch[k] = t.unsqueeze(0).float()
    obs_np = {k: v.numpy() for k, v in obs_batch.items()}

    with torch.no_grad():
        action, _ = agent(obs_np)
    action_np = action.squeeze(0).cpu().numpy()

    # 记录 vehicle_progress (应在第一辆完成后变为1.0)
    if step < 3 or (obs['vehicle_progress'] > 0).any():
        print(f"  step {step:3d} | actions={action_np} | vehicle_progress={obs['vehicle_progress']}")

    for t in range(N_TRAJ):
        route_history[t].append(int(action_np[t]))

    obs, reward, done, info = env.step(action_np)
    total_reward += reward
    if done.all():
        print(f"\n  Episode 结束，共 {step+1} 步")
        break

# ---- 检查每辆车的路线 ----
print("\n=== 各轨迹的每车行驶距离 ===")
both_active = 0
for t in range(N_TRAJ):
    v0, v1 = env.vehicle_distance[t]
    pct = v1 / (v0 + v1 + 1e-9) * 100
    flag = "✓ 两辆车都有路线" if v1 > 0.01 else "✗ 车2距离为0"
    print(f"  traj {t}: 车1={v0:.4f}  车2={v1:.4f}  总={v0+v1:.4f}  车2占{pct:.1f}%  {flag}")
    if v1 > 0.01:
        both_active += 1

print(f"\n  {both_active}/{N_TRAJ} 条轨迹中两辆车都有行驶路线")

# ---- 打印最佳轨迹的路线 ----
costs = -total_reward
best = int(np.argmin(costs))
print(f"\n=== 最佳轨迹 {best} (总距离={costs[best]:.4f}) 的路线序列 ===")
print(f"  {route_history[best]}")
print(f"  节点说明: 0=depot, 1~{NUM_PAIRS}=取货, {NUM_PAIRS+1}~{2*NUM_PAIRS}=送货")
print(f"  车2占距离比: {env.vehicle_distance[best,1]/(env.vehicle_distance[best].sum()+1e-9)*100:.1f}%")
