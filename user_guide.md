# RLOR 多车辆拼车路径规划 — 使用指南

> 环境：conda activate rlor  
> 工作目录：rlor/  
> 数据集：n2s_osm_marl/datasets/pdp_20.pkl（10对取送点 = 20节点 + 1 depot）

---

## 1. 训练

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python ppo_or_mv.py \
  --num-pairs 10 \
  --num-vehicles 2 \
  --makespan-weight 1.0 \
  --capacity-limit 40 \
  --n-traj 50 \
  --num-envs 512 \
  --num-steps 100 \
  --total-timesteps 6000000000 \
  --learning-rate 1e-3
```

- `--makespan-weight`：makespan 惩罚权重，reward = -(距离 + α×makespan)。设为 0 则退化为纯距离优化（会导致只用1辆车）。
- 模型自动保存在 `runs_mv/{env_id}__{exp_name}__{seed}__{timestamp}/ckpt/` 目录下。  
  例如：`runs_mv/mvcvrp-v0__ppo_or_mv__1__1709812345/ckpt/1000.pt`（每 1000 个 update 保存一次）
- TensorBoard 日志在 `runs_mv/` 目录下，用 `tensorboard --logdir runs_mv` 查看。

---

## 2. 评估

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python eval_mvcvrp.py \
  --checkpoint runs_mv/<run_name>/ckpt/<step>.pt \
  --dataset ../n2s_osm_marl/datasets/pdp_20.pkl \
  --num-pairs 10 \
  --num-vehicles 2 \
  --n-traj 50 \
  --n-test 256
```

- 输出 JSON 到 `results/mvcvrp_results_<timestamp>.json`，包含每个实例的坐标、各车路线、各车距离、总成本。
- 可用 `--output <path>` 指定输出路径。
- 打印摘要：平均总距离、makespan（最大单车距离）、各车均距。

---

## 3. 可视化

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python vis_mvcvrp.py \
  --results_file results/mvcvrp_results_<timestamp>.json \
  --instance_id 0
```

- 不指定 `--results_file` 时自动加载 `results/` 下最新的 JSON。
- `--instance_id`：要可视化的实例编号（默认 0）。
- 图片保存到 `results/` 目录下。
- 标注规则：红方块=depot，蓝圆=取货点，紫三角=送货点，不同颜色=不同车辆路线。

---

## 快速示例（完整流程）

```bash
cd /home/data/phuang/project2_3_ML/rlor
conda activate rlor
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# 1) 训练
python ppo_or_mv.py --num-pairs 10 --num-vehicles 2 --makespan-weight 1.0

# 2) 评估（替换为实际的 checkpoint 路径，查看 runs_mv/ 目录）
python eval_mvcvrp.py \
  --checkpoint runs_mv/mvcvrp-v0__ppo_or_mv__1__XXXXXXXXXX/ckpt/1000.pt \
  --dataset ../n2s_osm_marl/datasets/pdp_20.pkl \
  --num-pairs 10 --num-vehicles 2

# 3) 可视化
python vis_mvcvrp.py --instance_id 0
```

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `ppo_or_mv.py` | PPO 训练脚本（多车辆） |
| `eval_mvcvrp.py` | 模型评估，输出 JSON 结果 |
| `vis_mvcvrp.py` | 读取 JSON 结果并生成路线可视化图 |
| `envs/mvcvrp_vector_env.py` | 多车辆拼车环境（gym） |
| `envs/mvvrp_data.py` | n2s_osm_marl 数据集加载器 |