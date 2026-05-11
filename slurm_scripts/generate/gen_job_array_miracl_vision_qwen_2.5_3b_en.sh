#!/bin/bash
#SBATCH --job-name=miracl-infer-qwen-2.5-3b-en
#SBATCH --output=slurm_scripts/logs/miracl-infer-qwen-2.5-3b-en_%a.out
#SBATCH --error=slurm_scripts/logs/miracl-infer-qwen-2.5-3b-en_%a.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-9

# Activate your environment here, e.g.:
# conda activate serval

NUM_PARTITIONS=10

python gen_doc_miracl_vision_internvl_split.py \
  --dataset-name nvidia/miracl-vision \
  --language en \
  --chunk-size 128 \
  --model-name Qwen/Qwen2.5-VL-3B-Instruct \
  --output-dir generated_output_miracl_vision_qwen_2.5_3b \
  --num-partitions $NUM_PARTITIONS \
  --partition-index $SLURM_ARRAY_TASK_ID
