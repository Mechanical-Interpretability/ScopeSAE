# ScopeSAE: Model-Scope Feature Discovery with Interpretable Layer Selection

<p align="center">
  <a href="https://openreview.net/forum?id=NnmH2t52Uc#discussion">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-OpenReview-b31b1b.svg">
  </a>
  <a href="https://openreview.net/pdf?id=NnmH2t52Uc">
    <img alt="PDF" src="https://img.shields.io/badge/PDF-Download-2563eb.svg">
  </a>
  <a href="https://github.com/Mechanical-Interpretability/ScopeSAE">
    <img alt="Code" src="https://img.shields.io/badge/Code-GitHub-181717.svg">
  </a>
  <a href="#citation">
    <img alt="Citation" src="https://img.shields.io/badge/Cite-ScopeSAE-4b5563.svg">
  </a>
</p>

## Overview

**Sparse autoencoders** are typically trained on activations from a single layer, chosen before training begins. The resulting dictionary is therefore a description of that one layer's representational space. ScopeSAE starts from a different definition of the modeling subspace, based on predictive relevance. For each token, a gradient-based attribution scores every candidate layer by how much its hidden state contributes to the next-token prediction, and the most relevant state is selected. A single TopK SAE then learns a shared dictionary over these selected states, and each reconstruction is written back to the layer it came from. The interface is identical to that of a fixed-layer SAE, so standard evaluation protocols and downstream feature analyses apply without modification. Training over this subspace produces a dictionary with high feature utilization and low redundancy, along with an effect we call reconstruction-better-than-original: writing ScopeSAE's sparse reconstructions back into the model yields lower next-token cross-entropy than the model's own activations.

<p align="center">
  <img src="assets/ScopeSAE.png" alt="ScopeSAE framework overview" width="92%">
  <br>
  <em>Overview of ScopeSAE.</em>
</p>

## Installation

### Prerequisites

- Python 3.10 or 3.11
- CUDA-capable GPU
- PyTorch 2.6 or higher
- Hugging Face access to [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) (log in with `huggingface-cli login`)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Mechanical-Interpretability/ScopeSAE.git
cd ScopeSAE
```

### Step 2: Install Dependencies

Install a [PyTorch](https://pytorch.org/get-started/locally/) build that matches your CUDA version, then install the remaining packages:

```bash
pip install -r requirements.txt
```

### Step 3: Download Required Data and Models

```bash
python download.py
```

To use models or data you already have locally, set `model_path` or `data_path` in [config.yaml](config.yaml).

## Running the Full Pipeline

To train, evaluate and extract feature contexts in one run:

```bash
python main.py \
    --model ScopeSAE \
    --language_model llama1b \
    --dataset openwebtext2 \
    --k 64 \
    --batch_size 16 \
    --max_length 512 \
    --learning_rate 0.0005 \
    --train_tokens 100000000 \
    --eval_tokens 10000000 \
    --seed 42 \
    --device cuda:0
```

These are the default settings, so `python main.py` alone runs the same experiment. Defaults can also be changed in [config.yaml](config.yaml). Results are saved under `results/<run_name>/`.

| Option | Choices |
| --- | --- |
| `--model` | `ScopeSAE`, `TopK`, `RouteSAE`, `ReLU`, `Gated`, `ActivationPatching` |
| `--language_model` | `llama1b`, `qwen05b`, `qwen7b`, `llama8b` |
| `--dataset` | `openwebtext2`, `openwebtext`, `fineweb` |
| `--selection_mode` | `base`, `top3lcb` (ScopeSAE only) |
| `--label_source` | `ground_truth`, `model_argmax` (ScopeSAE only) |

## Individual Components

### 1. Training

Train a sparse autoencoder:

```bash
python main.py --stage train --model [ScopeSAE|TopK|RouteSAE|ReLU|Gated|ActivationPatching] [other args]
```

### 2. Evaluation

Evaluation reports all six metrics by default. To evaluate a subset, list only the desired names after `--metrics`.

```bash
python main.py --stage evaluate \
    --checkpoint_path SAE_models/your_model.pt \
    --metrics NormMSE KLDiv DeltaCE Recovered DictCosSim FeatureUtil
```

### 3. Feature Extraction

Extract contexts for activated features:

```bash
python main.py --stage apply --checkpoint_path SAE_models/your_model.pt [other args]
```

## Additional Experiments

The following experiments analyze a trained ScopeSAE checkpoint.

### 1. Mechanism Analysis

```bash
python -m experiments.causal_injection --checkpoint_path SAE_models/your_model.pt --run_name injection
python -m experiments.alpha_beta_sweep --source_results_dir results/injection/causal_injection
python -m experiments.high_dimensional_subspace --source_results_dir results/injection/causal_injection
python -m experiments.orthogonality --checkpoint_path SAE_models/your_model.pt --run_name geometry
python -m experiments.retention --input_csv results/geometry/orthogonality/token_details.csv
```

### 2. KL Fine-Tuning

```bash
python -m experiments.kl_finetune --checkpoint_path SAE_models/your_model.pt --run_name kl
```

### 3. Feature Steering

```bash
python download.py --dataset hh-rlhf
python -m experiments.clamp.discover --checkpoint_path SAE_models/your_model.pt --run_name discovery
python -m experiments.clamp.generate --checkpoint_path SAE_models/your_model.pt --discovery_path results/discovery/clamp/feature_discovery.json --run_name generation
python -m experiments.clamp.side_effects --checkpoint_path SAE_models/your_model.pt --discovery_path results/discovery/clamp/feature_discovery.json --run_name effects
```

Side effects are reported as PPL ratio, mean absolute entropy change, final-layer cosine similarity, and top-1 preservation rate in `results/effects/clamp/side_effects.json`.

## Citation

If you find ScopeSAE useful in your research, please cite:

```bibtex
@inproceedings{
zeng2026scopesae,
title={Scope{SAE}: Model-Scope Feature Discovery with Interpretable Layer Selection},
author={Qingwen Zeng and Zehao Fu and Shuyu Meng and Linghan Huang and Jiayi Zhang and Chenglin Wu and Ling Chen and Huaming Chen},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=NnmH2t52Uc}
}
```
