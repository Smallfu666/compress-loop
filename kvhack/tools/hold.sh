#!/bin/bash
#SBATCH -p 8gpus
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -J clzd-kvh-hold
#SBATCH -o logs/hold-%j.out
# Hold one GPU; work runs inside it with srun --jobid <id> --overlap -c 8.
hostname
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv,noheader
# A GPU stuck in a hardware slowdown runs at a few hundred MHz; give it back at once.
if nvidia-smi -q -d PERFORMANCE | grep -E "HW (Power Brake )?Slowdown" | grep -q ": Active"; then
  echo "BAD_GPU hardware slowdown active"; nvidia-smi -q -d PERFORMANCE; exit 1
fi
echo GPU_OK
sleep infinity
