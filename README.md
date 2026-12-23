# DeCon-DR

Official PyTorch implementation of **DeCon-DR: Lesion-Guided Orthogonal Feature Fusion and Directional Conformal Calibration for Multi-Center Diabetic Retinopathy Grading**.

## Overview

DeCon-DR combines frozen ophthalmic foundation encoders (**RET-CLIP** and **RETFound-MAE**) with a lightweight trainable orthogonal fusion head (0.79% trainable parameters) and post-hoc directional conformal risk calibration:

1. **Open-Vocabulary Lesion-Guided Spatial Aggregation (`decondr/ovla.py`)**: Computes patch-level affinities against 25 ICDR clinical lesion prompts and subtracts peak normal-anatomy (G0) affinity to suppress optic-disc and background artifacts without pixel-level supervision.
2. **Semantic-Guided Orthogonal Feature Fusion (`decondr/sgmd.py`)**: Performs uncertainty-routed four-quadrant aggregation, two-stage Gram-Schmidt orthogonal decomposition, and prompt-anchored hyperspherical ordinal prototype learning.
3. **Joint Ordinal Training & Cross-Domain Alignment (`decondr/losses.py`)**: Combines cross-entropy, severity-weighted cumulative binary cross-entropy, asymmetric margin penalty, ordinal prototype geometry, second-order moment alignment (CORAL), and counterfactual style intervention (CSI).
4. **Directional-Tail Conformal Risk Calibration (`decondr/calibration.py`)**: Penalizes downward expansion below the predicted mode ($\gamma > 1$) under asymmetric clinical risk control to reduce severe G3/G4 underestimation without altering point predictions.

## Repository Structure

```text
DeCon-DR/
├── decondr/
│   ├── ovla.py          # 25 ICDR clinical prompts & G0-contrasted spatial pooling
│   ├── sgmd.py          # Orthogonal dual-stream fusion head & hyperspherical prototypes
│   ├── losses.py        # Joint ordinal loss, CORAL alignment, and CSI regularization
│   └── calibration.py   # Directional-tail conformal risk calibration & triage metrics
├── scripts/
│   ├── train_eval.py    # 5-fold CV training and evaluation (in-domain / DG / UDA)
│   └── run_calibration.py # Post-hoc directional conformal calibration CLI
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Training and Evaluation (DG / UDA)

Prepare pre-extracted frozen dual-encoder features in `.npz` format (`cc`: `(N, 512)`, `gm`/`lm`: `(N, 1024)`, `op`: `(N, 72)`, `qc`: `(N, 4, 512)`, `qm`: `(N, 4, 1024)`, `y`: `(N,)` int in `0..4`, optional `group`: `(N,)`) and run:

```bash
# Source-only domain generalization (DG)
python scripts/train_eval.py \
  --fit-npz data/aptos_fit.npz \
  --cal-npz data/aptos_cal.npz \
  --test-npz data/ddr_test.npz \
  --concepts data/retclip_concepts_25x512.npy \
  --out-dir outputs/aptos_to_ddr_dg

# Unsupervised domain adaptation (UDA) with unlabeled target pool
python scripts/train_eval.py \
  --fit-npz data/aptos_fit.npz \
  --cal-npz data/aptos_cal.npz \
  --test-npz data/ddr_test.npz \
  --unlab-npz data/ddr_unlabeled.npz \
  --concepts data/retclip_concepts_25x512.npy \
  --out-dir outputs/aptos_to_ddr_uda
```

### 2. Directional Conformal Risk Calibration

```bash
python scripts/run_calibration.py \
  --preds-npz outputs/aptos_to_ddr_dg/predictions.npz \
  --gamma 1.75 \
  --severity-weight 3 \
  --budget 0.10
```
