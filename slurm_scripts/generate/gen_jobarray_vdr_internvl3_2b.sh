#!/bin/bash
#SBATCH --job-name=gen-desc-vdr-internvl3-2b
#SBATCH --output=slurm_scripts/logs/%x_%a.out
#SBATCH --error=slurm_scripts/logs/%x_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-4

# Activate your environment here, e.g.:
# conda activate serval

SUBSETS=(
  "vidore/synthetic_mit_biomedical_tissue_interactions_unfiltered"
  "vidore/synthetic_economics_macro_economy_2024_filtered_v1.0"
  "vidore/restaurant_esg_reports_beir"
  "vidore/synthetic_rse_restaurant_filtered_v1.0"
  "vidore/synthetic_axa_filtered_v1.0"
)

subset=${SUBSETS[$SLURM_ARRAY_TASK_ID]}
echo "Running subset: $subset (task $SLURM_ARRAY_TASK_ID)"

python gen_doc_vidore_internvl.py \
  --subset "$subset" \
  --batch-size 256 \
  --model-name OpenGVLab/InternVL3-2B \
  --output-dir generated_output_vidore_internvl3_2B
