"""
PPO training script for Multi-Vehicle Ride-sharing CVRP.

Usage:
  python ppo_or_mv.py --num-pairs 10 --num-vehicles 2 --n-traj 50 --num-envs 512

For evaluation on n2s_osm_marl test set:
  python ppo_or_mv.py --num-pairs 10 --num-vehicles 2 --eval-dataset ../n2s_osm_marl/datasets/pdp_20.pkl
"""

import argparse
import os
import random
import shutil
import time
from distutils.util import strtobool

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default="ppo_or_mv",
        help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True)
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True)
    parser.add_argument("--track", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True)
    parser.add_argument("--wandb-project-name", type=str, default="cleanRL")
    parser.add_argument("--wandb-entity", type=str, default=None)

    # Problem specific
    parser.add_argument("--problem", type=str, default="mvcvrp")
    parser.add_argument("--env-id", type=str, default="mvcvrp-v0")
    parser.add_argument("--env-entry-point", type=str, default="envs.mvcvrp_vector_env:MVCVRPVectorEnv")
    parser.add_argument("--num-pairs", type=int, default=10,
        help="Number of pickup-delivery pairs")
    parser.add_argument("--num-vehicles", type=int, default=2,
        help="Number of vehicles")
    parser.add_argument("--capacity-limit", type=int, default=40,
        help="Max load per vehicle")
    parser.add_argument("--makespan-weight", type=float, default=1.0,
        help="Weight for makespan penalty in reward (0=distance only, 1=distance+makespan)")

    # Training
    parser.add_argument("--total-timesteps", type=int, default=6_000_000_000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--n-traj", type=int, default=50)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--multi-greedy-inference", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True)

    # Evaluation dataset
    parser.add_argument("--eval-dataset", type=str, default=None,
        help="Path to n2s_osm_marl dataset pkl for evaluation")

    args = parser.parse_args()
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    return args


from wrappers.recordWrapper import RecordEpisodeStatistics
from models.attention_model_wrapper import Agent
from wrappers.syncVectorEnvPomo import SyncVectorEnv


def make_env(env_id, seed, cfg={}):
    def thunk():
        env = gym.make(env_id, **cfg)
        env = RecordEpisodeStatistics(env)
        env.seed(seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env
    return thunk


if __name__ == "__main__":
    args = parse_args()
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project_name, entity=args.wandb_entity,
            sync_tensorboard=True, config=vars(args), name=run_name,
            monitor_gym=True, save_code=True,
        )

    writer = SummaryWriter(f"runs_mv/{run_name}")
    writer.add_text("hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])))
    os.makedirs(os.path.join(f"runs_mv/{run_name}", "ckpt"), exist_ok=True)
    shutil.copy(__file__, os.path.join(f"runs_mv/{run_name}", "main.py"))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # --- Register environment ---
    gym.envs.register(id=args.env_id, entry_point=args.env_entry_point)

    env_cfg = {
        "num_pairs": args.num_pairs,
        "num_vehicles": args.num_vehicles,
        "capacity_limit": args.capacity_limit,
        "makespan_weight": args.makespan_weight,
        "n_traj": args.n_traj,
        "eval_data": False,
    }

    # Training envs
    envs = SyncVectorEnv([
        make_env(args.env_id, args.seed + i, cfg=env_cfg)
        for i in range(args.num_envs)
    ])

    # Test envs
    test_cfg = env_cfg.copy()
    test_envs = SyncVectorEnv([
        make_env(args.env_id, args.seed + args.num_envs + i, cfg=test_cfg)
        for i in range(args.n_test)
    ])

    assert isinstance(envs.single_action_space, gym.spaces.MultiDiscrete)

    # --- Agent ---
    agent = Agent(device=device, name=args.problem).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, weight_decay=args.weight_decay)

    # --- Storage ---
    obs = [None] * args.num_steps
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs, args.n_traj)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs, args.n_traj)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs, args.n_traj)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs, args.n_traj)).to(device)

    # --- Training loop ---
    global_step = 0
    start_time = time.time()
    next_obs = envs.reset()
    next_done = torch.zeros(args.num_envs, args.n_traj).to(device)
    num_updates = args.total_timesteps // args.batch_size

    for update in range(1, num_updates + 1):
        agent.train()

        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        next_obs = envs.reset()
        encoder_state = agent.backbone.encode(next_obs)
        next_done = torch.zeros(args.num_envs, args.n_traj).to(device)
        r = []

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value, _ = agent.get_action_and_value_cached(
                    next_obs, state=encoder_state
                )
                action = action.view(args.num_envs, args.n_traj)
                values[step] = value.view(args.num_envs, args.n_traj)

            actions[step] = action
            logprobs[step] = logprob.view(args.num_envs, args.n_traj)

            next_obs, reward, done, info = envs.step(action.cpu().numpy())
            rewards[step] = torch.tensor(reward).to(device)
            next_done = torch.Tensor(done).to(device)

            for item in info:
                if "episode" in item.keys():
                    r.append(item)

        print("completed_episodes=", len(r))
        if len(r) > 0:
            avg_episodic_return = np.mean([rollout["episode"]["r"].mean() for rollout in r])
            max_episodic_return = np.mean([rollout["episode"]["r"].max() for rollout in r])
            avg_episodic_length = np.mean([rollout["episode"]["l"].mean() for rollout in r])

            # Multi-vehicle metrics
            has_mv = "total_distance" in r[0]["episode"]
            if has_mv:
                avg_distance = np.mean([rollout["episode"]["total_distance"] for rollout in r])
                avg_makespan = np.mean([rollout["episode"]["makespan"] for rollout in r])
                avg_vdists = np.mean([rollout["episode"]["vehicle_distances"] for rollout in r], axis=0)
                print(f"[Train] global_step={global_step}\n"
                      f"  avg_cost(dist+ms)={-avg_episodic_return:.4f}\n"
                      f"  best_cost(dist+ms)={-max_episodic_return:.4f}\n"
                      f"  avg_distance={avg_distance:.4f}  avg_makespan={avg_makespan:.4f}\n"
                      f"  per_vehicle_dist={[f'{d:.3f}' for d in avg_vdists]}\n"
                      f"  avg_length={avg_episodic_length:.1f}")
                writer.add_scalar("charts/avg_distance", avg_distance, global_step)
                writer.add_scalar("charts/avg_makespan", avg_makespan, global_step)
                for vi, vd in enumerate(avg_vdists):
                    writer.add_scalar(f"charts/vehicle_{vi}_distance", vd, global_step)
            else:
                print(f"[Train] global_step={global_step}\n"
                      f"  avg_return={avg_episodic_return:.4f}\n"
                      f"  max_return={max_episodic_return:.4f}\n"
                      f"  avg_length={avg_episodic_length:.1f}")

            writer.add_scalar("charts/episodic_return_mean", avg_episodic_return, global_step)
            writer.add_scalar("charts/episodic_return_max", max_episodic_return, global_step)
            writer.add_scalar("charts/episodic_length", avg_episodic_length, global_step)

        # Bootstrap
        with torch.no_grad():
            next_value = agent.get_value_cached(next_obs, encoder_state).squeeze(-1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = torch.zeros(args.num_envs, args.n_traj).to(device)
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        # Flatten
        b_obs = {k: np.concatenate([obs_[k] for obs_ in obs]) for k in envs.single_observation_space}
        b_logprobs = logprobs.reshape(-1, args.n_traj)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1, args.n_traj)
        b_returns = returns.reshape(-1, args.n_traj)
        b_values = values.reshape(-1, args.n_traj)

        # PPO update
        assert args.num_envs % args.num_minibatches == 0
        envsperbatch = args.num_envs // args.num_minibatches
        envinds = np.arange(args.num_envs)
        flatinds = np.arange(args.batch_size).reshape(args.num_steps, args.num_envs)
        clipfracs = []

        for epoch in range(args.update_epochs):
            np.random.shuffle(envinds)
            for start in range(0, args.num_envs, envsperbatch):
                end = start + envsperbatch
                mbenvinds = envinds[start:end]
                mb_inds = flatinds[:, mbenvinds].ravel()
                r_inds = np.tile(np.arange(envsperbatch), args.num_steps)

                cur_obs = {k: v[mbenvinds] for k, v in obs[0].items()}
                encoder_state = agent.backbone.encode(cur_obs)
                _, newlogprob, entropy, newvalue, _ = agent.get_action_and_value_cached(
                    {k: v[mb_inds] for k, v in b_obs.items()},
                    b_actions.long()[mb_inds],
                    (embedding[r_inds, :] for embedding in encoder_state),
                )

                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1, args.n_traj)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef)
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
                    break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        if update % 1000 == 0 or update == num_updates:
            torch.save(agent.state_dict(), f"runs_mv/{run_name}/ckpt/{update}.pt")

        # --- Evaluation ---
        if update % 100 == 0 or update == num_updates:
            agent.eval()
            test_obs = test_envs.reset()
            r = []
            for step in range(args.num_steps):
                with torch.no_grad():
                    action, logits = agent(test_obs)

                if step == 0 and args.multi_greedy_inference:
                    pickup_actions = torch.arange(1, args.num_pairs + 1)
                    if args.n_traj <= args.num_pairs:
                        action = pickup_actions[:args.n_traj].repeat(args.n_test, 1)
                    else:
                        repeated = pickup_actions.repeat((args.n_traj // args.num_pairs) + 1)
                        action = repeated[:args.n_traj].repeat(args.n_test, 1)

                test_obs, _, _, test_info = test_envs.step(action.cpu().numpy())
                for item in test_info:
                    if "episode" in item.keys():
                        r.append(item)

            if len(r) > 0:
                avg_return = np.mean([rollout["episode"]["r"].mean() for rollout in r])
                max_return = np.mean([rollout["episode"]["r"].max() for rollout in r])
                avg_length = np.mean([rollout["episode"]["l"].mean() for rollout in r])

                has_mv = "total_distance" in r[0]["episode"]
                if has_mv:
                    avg_dist = np.mean([rollout["episode"]["total_distance"] for rollout in r])
                    avg_ms = np.mean([rollout["episode"]["makespan"] for rollout in r])
                    avg_vd = np.mean([rollout["episode"]["vehicle_distances"] for rollout in r], axis=0)
                    print(f"[Test] best_cost={-max_return:.4f}  distance={avg_dist:.4f}  makespan={avg_ms:.4f}  per_vehicle={[f'{d:.3f}' for d in avg_vd]}")
                    writer.add_scalar("test/avg_distance", avg_dist, global_step)
                    writer.add_scalar("test/avg_makespan", avg_ms, global_step)
                else:
                    print(f"[Test] return_max={max_return:.4f}")

                writer.add_scalar("test/episodic_return_mean", avg_return, global_step)
                writer.add_scalar("test/episodic_return_max", max_return, global_step)
                writer.add_scalar("test/episodic_length", avg_length, global_step)

    envs.close()
    writer.close()
