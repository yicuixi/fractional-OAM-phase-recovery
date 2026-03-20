# Precision Recognition of Fractional Vortex Modes via Phase Recovery under Turbulence with Few Samples Learning

This repository contains the code and data for the paper published in *Device* (Cell Press).

## Overview

We present an AI approach for fractional optical orbital angular momentum (OAM) mode recognition under atmospheric turbulence. The method consists of:

1. **Phase Recovery** — An attention-enhanced ResUNet (AttResUNet) reconstructs turbulence-distorted shearing interferograms
2. **Classification** — A lightweight OAM attention classifier identifies fractional OAM modes from recovered images
3. **Transfer Learning** — Cross-resolution and cross-turbulence transfer learning for rapid adaptation
4. **Occlusion Robustness** — Augmented training maintains >90% accuracy at 50% area occlusion
5. **Image Transmission** — A 2D image transmission system validates practical applicability

## Repository Structure

```
├── phase recovery/
│   ├── unet_ra.py                          # AttResUNet model architecture
│   ├── train_phase_recovery.py             # Single-turbulence training & cross-turbulence/cross-resolution transfer
│   ├── train_phase_recovery_mixed.py       # Mixed-turbulence training
│   ├── test_phase_recovery.py              # Single-turbulence model evaluation
│   ├── test_phase_recovery_mixed.py        # Mixed-turbulence model evaluation
│   ├── dataset_split_single_turbulence.py  # Single-turbulence dataset splitting (for cross-turbulence experiments)
│   └── dataset_split_mixed_turbulence.py   # Mixed-turbulence dataset splitting
├── recognition/
│   ├── train_classifier.py                 # OAM attention classifier (model + training)
│   ├── test_classifier.py                  # Classifier testing with Test-Time Augmentation (TTA)
│   └── split_classifier_dataset.py         # Classification dataset preparation (stratified sampling)
├── occlusion/
│   └── occlusion_dataset_generation.py     # Occlusion augmentation and robustness analysis
├── image_transmission_system.py            # 2D image transmission + TensorRT inference
├── checkpoints/                            # Pre-trained model weights
│   ├── attresunet_mixed_0.1.pth            # Phase recovery model (mixed turbulence, resolution 0.1)
│   ├── attresunet_transfer_0.01.pth        # Phase recovery model (transferred from 0.1 → 0.01)
│   ├── attresunet_cross_turbulence_1e-13.pth  # Phase recovery model (cross-turbulence transfer to Cn²=1e-13)
│   ├── attresunet_occlusion_0.1.pth       # Phase recovery model (occlusion-augmented, 7500+1500 images)
│   ├── classifier_0.1_9samples.pth         # OAM classifier (resolution 0.1, 9 samples/class)
│   ├── classifier_0.01_ensemble_1.pth      # Ensemble classifier 1/3 (resolution 0.01, batch_size=20)
│   ├── classifier_0.01_ensemble_2.pth      # Ensemble classifier 2/3 (resolution 0.01, batch_size=32)
│   ├── classifier_0.01_ensemble_3.pth      # Ensemble classifier 3/3 (resolution 0.01, batch_size=64)
│   └── ensemble_weights_0.01.pth           # Learned ensemble combination weights
├── DataSet/                                # Raw experimental data
│   ├── 0.1/                                # OAM resolution 0.1 (l=1.0 to 1.9)
│   ├── 0.01/                               # OAM resolution 0.01 (l=1.00 to 1.09)
│   └── 1e-13/                              # Unseen turbulence data for cross-turbulence transfer
├── requirements.txt
└── README.md
```

## Dataset

Each dataset contains 7,500 images (10 OAM modes × 3 turbulence strengths × 250 images):

| Resolution | OAM modes | Turbulence strengths (Cn²) |
|------------|-----------|---------------------------|
| 0.1  | l = 1.0 to 1.9   | 5×10⁻¹⁵, 5×10⁻¹⁴, 5×10⁻¹³ m⁻²/³ |
| 0.01 | l = 1.00 to 1.09  | 5×10⁻¹⁵, 5×10⁻¹⁴, 5×10⁻¹³ m⁻²/³ |

Images are 256×256 grayscale shearing interferograms captured by CCD. Each subfolder `l=X.X/` contains images named as `l=X.X_{id}_{strength}.png`.

The `clean/` subfolder contains ground-truth reference images without turbulence.

For **occlusion robustness** (resolution 0.1 only), an additional 1,500 occlusion-augmented images are generated and added to the training set for retraining.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare dataset

Split raw data into train/val/test (7:1.5:1.5):

```bash
cd "phase recovery"

# Mixed-turbulence dataset (all Cn² values mixed)
python dataset_split_mixed_turbulence.py --data_root ../DataSet/0.1 --save_dir ../data/split_0.1

# Single-turbulence dataset (split per Cn², for cross-turbulence experiments)
python dataset_split_single_turbulence.py --data_root ../DataSet/0.1 --save_dir ../data/split_0.1_single
```

### 3. Train phase recovery

**Mixed-turbulence training:**

```bash
python train_phase_recovery_mixed.py \
    --train_dir ../data/split_0.1/train \
    --val_dir ../data/split_0.1/val \
    --clean_dir ../DataSet/0.1/clean \
    --save_dir ../results/phase_recovery_mixed
```

**Cross-resolution transfer (0.1 → 0.01):**

```bash
python train_phase_recovery_mixed.py \
    --train_dir ../data/split_0.01/train \
    --val_dir ../data/split_0.01/val \
    --clean_dir ../DataSet/0.01/clean \
    --save_dir ../results/transfer_0.01 \
    --pretrained_path ../checkpoints/attresunet_mixed_0.1.pth
```

**Cross-turbulence transfer** (e.g., train on 5e-15, transfer to 1e-13):

```bash
python train_phase_recovery.py \
    --train_dir ../data/split_0.1_single/1e-13/train \
    --val_dir ../data/split_0.1_single/1e-13/val \
    --clean_dir ../DataSet/0.1/clean \
    --save_dir ../results/cross_turbulence_1e-13 \
    --pretrained_path ../checkpoints/attresunet_mixed_0.1.pth
```

### 4. Test phase recovery

```bash
python test_phase_recovery_mixed.py \
    --model_path ../checkpoints/attresunet_mixed_0.1.pth \
    --test_dir ../data/split_0.1/test \
    --clean_dir ../DataSet/0.1/clean \
    --output_dir ../results/test_output
```

### 5. Train and test classifier

```bash
cd ../recognition

# Prepare classification dataset (stratified sampling, 9 train / 6 val per class)
python split_classifier_dataset.py

# Train OAM attention classifier
python train_classifier.py

# Test with TTA
python test_classifier.py
```

### 6. Occlusion robustness (resolution 0.1)

Generate 1,500 occlusion-augmented images and add them to the training set, then retrain:

```bash
cd ../occlusion
python occlusion_dataset_generation.py
```

### 7. Image transmission system

Run the full image encoding → OAM transmission → decoding pipeline:

```bash
cd ..
python image_transmission_system.py
```

## Pre-trained Checkpoints

| File | Description | Size |
|------|-------------|------|
| `attresunet_mixed_0.1.pth` | Phase recovery, mixed turbulence, resolution 0.1 | 376 MB |
| `attresunet_transfer_0.01.pth` | Phase recovery, cross-resolution transfer (0.1→0.01) | 261 MB |
| `attresunet_cross_turbulence_1e-13.pth` | Phase recovery, cross-turbulence transfer to Cn²=1e-13 | 376 MB |
| `attresunet_occlusion_0.1.pth` | Phase recovery, occlusion-augmented training (7500+1500 images) | 376 MB |
| `classifier_0.1_9samples.pth` | OAM classifier, resolution 0.1 (9 samples/class) | 7 MB |
| `classifier_0.01_ensemble_{1,2,3}.pth` | Ensemble classifiers, resolution 0.01 (batch 20/32/64) | 7 MB each |
| `ensemble_weights_0.01.pth` | Learned ensemble combination weights | <1 MB |

## Key Hyperparameters

| Component | Parameter | Value |
|-----------|-----------|-------|
| AttResUNet | Optimizer | AdamW, lr=2×10⁻⁴ |
| | Batch size | 32 (train), 16 (val) |
| | LR scheduler | ReduceLROnPlateau, factor=0.5 |
| | Gradient clipping | max_norm=1.0 |
| Transfer learning | Encoder lr | 5×10⁻⁵ |
| | Decoder lr | 1×10⁻⁴ |
| Classifier | Optimizer | AdamW, lr=2×10⁻⁴, weight_decay=5×10⁻⁴ |
| | LR scheduler | Cosine annealing |
| | Label smoothing | 0.1 |
| | Early stopping patience | 40 epochs |
| | Training samples | 9 per class (3 per turbulence) |
| | Validation samples | 6 per class (2 per turbulence) |
| | Test samples | 150 (5 per class per turbulence) |

## Hardware

- Phase recovery training: NVIDIA RTX 4090
- Classification training: NVIDIA GeForce RTX 4060 Laptop GPU

## Reproducibility Note

Due to GPU non-determinism and hardware differences, exact numerical results may vary slightly. The overall trends and conclusions are reproducible.

## Citation

If you use this code, please cite our paper:

```
Q. Chu, Y. Yin, J. Zhou, Q. Gu, C. Guo, Y. Xia, "Precision recognition of fractional vortex modes
via phase recovery under turbulence with a few samples learning," Device (2026).
```

## License

This project is released for academic use. Please contact yxia@phy.ecnu.edu.cn for commercial licensing.
