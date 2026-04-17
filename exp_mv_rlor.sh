#!/bin/bash
# Multi-Vehicle Ride-sharing RLOR Training Script
# 25 pairs (50 nodes + depot), 2 vehicles

set -e

cd "$(dirname "$0")"
eval "$(conda shell.bash hook 2>/dev/null)"
conda activate rlor
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

START_TIME=$(date +%s)
echo "Training started at $(date)"

python ppo_or_mv.py \
  --exp-name mvcvrp_p25_v2_new \
  --seed 1 \
  --num-pairs 25 \
  --num-vehicles 2 \
  --capacity-limit 40 \
  --makespan-weight 1.0 \
  --n-traj 50 \
  --num-envs 512 \
  --num-steps 100 \
  --total-timesteps 1000000000 \
  --learning-rate 1e-3 \
  --anneal-lr True \
  --eval-dataset ../n2s_osm_marl/datasets/pdp_50.pkl

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECONDS=$((ELAPSED % 60))
echo "Training finished at $(date)"
echo "Total time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
