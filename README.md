# FAST (CVPR 2026)

Official repository for the CVPR 2026 paper:

**FAST: Topology-Aware Frequency-Domain Distribution Matching for Coreset Selection**  
arXiv: `arXiv:2511.19476`

---

## Overview

FAST is a coreset selection framework that matches the **frequency-domain statistics** of the original dataset while being **topology-aware** via graph/UMAP-based structure. The repo provides:

- Frequency-domain distribution matching with Random Fourier Features (RFF)
- Topology-aware embedding / graph construction (UMAP-spectral style)
- MinMax optimization-based prototype selection
- Per-class distillation / coreset selection (recommended for class-balanced datasets)
- Optional visualization and dataset export utilities

---

## Main Components

Core implementation has been modularized under `FAST/fsm/`:

- **UMAP + graph + spectral init**: `FAST/fsm/umap_spectral.py`
  - `GraphConstructor`, `UMAPSpectral`, `RFFBank`, `RFFMix`
- **MinMax coreset optimizer**: `FAST/fsm/minmax_distiller.py`
  - `MinMaxDistiller`
- **Frequency scoring/sampling**: `FAST/fsm/frequency_selector.py`
  - `DiscriminativeFrequencySelector`
- **Per-class selection pipeline**: `FAST/fsm/per_class.py`
  - `run_per_class_selection`, `umap_select_indices_perclass`
- **Top-level pipeline**: `FAST/fsm/pipeline.py`
  - `run(...)`

The **CLI entry script** is:

- `FAST/frequency_spectrum_metching.py`

---

## Repository Structure (high level)

```
.
├── FAST/
│   ├── frequency_spectrum_metching.py        # CLI entry (thin wrapper)
│   └── fsm/                                  # FAST core modules
│       ├── __init__.py
│       ├── utils.py
│       ├── optim.py
│       ├── align.py
│       ├── umap_spectral.py
│       ├── frequency_selector.py
│       ├── minmax_distiller.py
│       ├── per_class.py
│       └── pipeline.py
├── requirements_fast.txt
└── environment_fast.yml
```

> Note: This workspace may contain multiple research codebases. FAST itself is under `FAST/`.

---

## Installation

### Option A: pip

```bash
python -m pip install -r requirements_fast.txt
```

### Option B: conda

```bash
conda env create -f environment_fast.yml
conda activate fast
```

---

## Running

### 1) Coreset selection / distillation (default pipeline)

The main entry is:

```bash
python FAST/frequency_spectrum_metching.py \
  --dataset cifar10 \
  --retain 0.10 \
  --outdir ./ablation_outputs \
  --gpus 0 \
  --x_source pixels \
  --per_class_distill
```

Common flags:

- `--dataset`: dataset name (e.g., `cifar10`, `cifar100`, `svhn`, `dtd`, `resisc45`, ...)
- `--retain`: keep ratio for the coreset (e.g., `0.05`, `0.10`)
- `--x_source`: feature source, e.g. `pixels` / `resnet50` / `resnet50_custom`
- `--per_class_distill`: enable per-class distillation (recommended)
- `--per_class_retain_ratio`: per-class retain ratio (optional)
- `--min_samples_per_class`: enforce a minimum per class
- `--viz`: enable visualization outputs (if available)
- `--save_distilled_dir`: export selected samples to an image folder (if export utilities are available)

### 2) Using the pipeline from Python

```python
from FAST.fsm.pipeline import run

run(dataset="cifar10", retain=0.1, per_class_distill=True, outdir="./outputs", gpu_ids="0")
```

---

## Notes on utilities / dataset backends

The top-level pipeline calls helper modules such as:

- `dataset_training_manager.py`
- `visualization_stats.py`
- `export_distilled_dataset.py`

These are expected to be importable in your environment (i.e., on `PYTHONPATH`).  
If you keep them under a subfolder, add that folder to `PYTHONPATH` before running:

```bash
export PYTHONPATH="$PWD/<path-to-distill-utils>:$PYTHONPATH"
```

---

## Citation

If you find this repository useful, please cite the FAST paper (CVPR 2026).  
(BibTeX will be added after camera-ready.)

