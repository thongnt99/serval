# SERVAL: Surprisingly Effective Zero-Shot Visual Document Retrieval Powered by Large Vision and Language Models

[![Paper](https://img.shields.io/badge/EMNLP%202025-Paper-blue)](https://aclanthology.org/2025.emnlp-main.1568.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2509.15432-b31b1b)](https://arxiv.org/abs/2509.15432)

## Overview

SERVAL is a **zero-shot generate-and-encode pipeline** for visual document retrieval. Instead of training expensive end-to-end vision-language retrieval models, we:

1. **Generate**: Use a vision-language model (VLM) to produce detailed text descriptions of document images
2. **Encode & Retrieve**: Use standard pretrained text encoders to embed these descriptions and perform retrieval

This simple approach achieves performance competitive with supervised methods on ViDoRe-v2 and MIRACL-Vision benchmarks, without any task-specific training.

## Installation

```bash
pip install -r requirements.txt
```

For document description generation, install one of the following backends:

```bash
# For Qwen2.5-VL models (via vLLM)
pip install vllm>=0.7.0

# For InternVL3 models (via lmdeploy)
pip install lmdeploy>=0.6.0
```

## Usage

### Step 1: Generate Document Descriptions

**Using Qwen2.5-VL (via vLLM):**
```bash
python gen_doc_vidore.py \
  --subset vidore/synthetic_mit_biomedical_tissue_interactions_unfiltered \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct-AWQ \
  --output-dir generated_output_vidore_7B \
  --batch-size 256
```

**Using InternVL3 (via lmdeploy):**
```bash
python gen_doc_vidore_internvl.py \
  --subset vidore/synthetic_mit_biomedical_tissue_interactions_unfiltered \
  --model-name OpenGVLab/InternVL3-2B \
  --output-dir generated_output_vidore_internvl3_2B \
  --batch-size 256
```

**For MIRACL-Vision (with data partitioning for multi-GPU):**
```bash
python gen_doc_miracl_vision_internvl_split.py \
  --dataset-name nvidia/miracl-vision \
  --language en \
  --model-name OpenGVLab/InternVL3-2B \
  --output-dir generated_output_miracl_vision \
  --num-partitions 10 \
  --partition-index 0
```

### Step 2: Evaluate Retrieval

**On ViDoRe-v2:**
```bash
python eval_vidore.py \
  --gen-dir generated_output_vidore_7B \
  --models bm25 splade me5_base me5_large sfr inf \
  --output-file evaluation_results_vidore.json
```

**On MIRACL-Vision:**
```bash
python eval_miracle_vision.py \
  --gen-dir generated_output_miracl_vision \
  --models bm25 me5_base me5_large inf_small \
  --languages en de zh fr th ar yo sw id \
  --output-file evaluation_results_miracl.json
```

## Supported Models

### VLMs for Description Generation

| Model | Parameters | Backend | Script |
|-------|-----------|---------|--------|
| Qwen2.5-VL-7B | 7B | vLLM | `gen_doc_vidore.py` |
| Qwen2.5-VL-32B | 32B | vLLM | `gen_doc_vidore.py` |
| Qwen2.5-VL-72B | 72B | vLLM | `gen_doc_vidore.py` |
| InternVL3-2B | 2B | lmdeploy | `gen_doc_vidore_internvl.py` |
| InternVL3-8B | 8B | lmdeploy | `gen_doc_vidore_internvl.py` |
| InternVL3-14B | 14B | lmdeploy | `gen_doc_vidore_internvl.py` |

### Text Retrievers for Evaluation

| Model | Type | Registry Name |
|-------|------|---------------|
| BM25 (grid-searched) | Sparse | `bm25` |
| SPLADE-v3 | Learned Sparse | `splade` |
| mE5-base | Dense | `me5_base` |
| mE5-large | Dense | `me5_large` |
| SFR-Embedding-Mistral | Dense | `sfr` |
| inf-retriever-v1-1.5b | Dense | `inf_small` |
| inf-retriever-v1 | Dense | `inf` |

## SLURM Examples

Example job scripts for HPC clusters are in `slurm_scripts/`:
- `slurm_scripts/generate/` — Job array scripts for parallel description generation
- `slurm_scripts/evaluation/` — Evaluation scripts

## Citation

```bibtex
@inproceedings{nguyen2025serval,
  title={SERVAL: Surprisingly Effective Zero-Shot Visual Document Retrieval Powered by Large Vision and Language Models},
  author={Nguyen, Thong and Lei, Yibin and Ju, Jia-Huei and Yates, Andrew},
  booktitle={Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  year={2025}
}
```
