# 🔢 Convolutional Autoencoder on SVHN

> Unsupervised Representation Learning with Latent Dimension Ablation (64 vs 16)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-SVHN-lightgrey)](http://ufldl.stanford.edu/housenumbers/)

---

## 📖 Overview

This lab implements a **Convolutional Autoencoder** trained in a fully **unsupervised** manner on the **Street View House Numbers (SVHN)** dataset — labels are completely ignored. The goal is to learn compressed latent representations of digit images and study the effect of bottleneck size on reconstruction quality.

Two autoencoders are trained and compared:
- **latent_dim = 64** — 48× compression (3,072 → 64 values)
- **latent_dim = 16** — 192× compression (3,072 → 16 values)

| Config | Compression | Test MSE | Reconstruction Quality |
|---|---|---|---|
| latent_dim = 64 | 48× | Lower ✅ | Sharper, more detailed |
| latent_dim = 16 | 192× | Higher ⚠️ | Blurrier, coarser |

> **Key insight:** Even at 16 dimensions the autoencoder reconstructs recognisable house numbers — proving the latent space preserves semantically essential information (digit identity and layout) even under aggressive compression.

---

## 🗃️ Dataset

**Street View House Numbers (SVHN)** — real-world digit images cropped from Google Street View house numbers, downloaded via `torchvision`.

| Split | Samples |
|---|---|
| Train | 73,257 |
| Test | 26,032 |
| Image shape | 3 × 32 × 32 |

Labels are **discarded** — only pixel values are used for reconstruction training.

---

## 🏗️ Architecture

### Encoder: (B, 3, 32, 32) → (B, latent_dim)

```
Conv2D(3→32,  stride=2) → BN → ReLU    → (B, 32, 16, 16)
Conv2D(32→64, stride=2) → BN → ReLU    → (B, 64,  8,  8)
Conv2D(64→128,stride=2) → BN → ReLU    → (B, 128,  4,  4)
Flatten → Linear(2048 → latent_dim)
```

### Decoder: (B, latent_dim) → (B, 3, 32, 32)

```
Linear(latent_dim → 2048) → Reshape (B, 128, 4, 4)
ConvTranspose2D(128→64)  → BN → ReLU   → (B, 64,  8,  8)
ConvTranspose2D(64→32)   → BN → ReLU   → (B, 32, 16, 16)
ConvTranspose2D(32→3)    → Sigmoid      → (B,  3, 32, 32)
```

All encoder convolutions use **stride = 2** for progressive spatial downsampling. All decoder transpose convolutions use **stride = 2 + output_padding = 1** for symmetric upsampling.

---

## 🔬 Experiments

### Experiment A — latent_dim = 64 (20 epochs)
- **48× compression**: 3,072 → 64
- Encoder retains fine details: digit stroke thickness, background colour, relative digit positions
- Lower test MSE; visually crisp reconstructions

### Experiment B — latent_dim = 16 (20 epochs)
- **192× compression**: 3,072 → 16
- Bottleneck forces encoder to retain only coarsest structure: rough digit shape, dominant colour
- Higher test MSE; blurrier reconstructions — fine texture and sharp edges discarded

### Quantitative Comparison
```
Final Test MSE  |  latent_dim = 64 : [measured at runtime]
Final Test MSE  |  latent_dim = 16 : [measured at runtime]
Δ MSE (16 − 64) : [positive — 16 loses fidelity]
```

---

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Batch size | 128 |
| Epochs | 20 |
| Optimizer | Adam |
| Learning rate | 1 × 10⁻³ |
| Loss function | MSE (pixel-level reconstruction) |
| Seed | 42 |

---

## 💡 Latent Representation Concepts

### What is a Latent Representation?
A compressed, low-dimensional vector produced by the encoder that distills the most essential features of an input — colour gradients, digit shapes, edges — into a small embedding. Semantically similar images ideally cluster together in this latent space.

### Compression-Fidelity Trade-off
| Latent Size | Compression | Fidelity | Use Case |
|---|---|---|---|
| Larger (e.g. 64) | Less aggressive | Higher | Reconstruction, generation |
| Smaller (e.g. 16) | More aggressive | Lower | Compact embeddings, generalisation |

### Why Autoencoders?
Autoencoders train without labels by forcing the network to reconstruct its own input through a narrow bottleneck. The learned latent space can then be used for:
- **Dimensionality reduction** (nonlinear PCA)
- **Anomaly detection** (inputs that reconstruct poorly are outliers)
- **Generative modeling** (foundation for VAEs)
- **Transfer learning** (encoder features reused for downstream tasks)

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install torch torchvision scipy matplotlib numpy
```

### Run
Open `svhn_autoencoder.ipynb` in Jupyter or Google Colab. The SVHN dataset is downloaded automatically via `torchvision`.

### Notebook Structure

| Section | Description |
|---|---|
| Intro | Latent representation concepts and autoencoder theory |
| 1 | SVHN dataset loading and sample visualization |
| 2 | Encoder / Decoder / ConvAutoencoder architecture + sanity check |
| 3 | Training utility function (`train_autoencoder`) |
| 4 | Experiment A: latent_dim = 64 — training + reconstructions + loss curve |
| 4.2 | Latent vector extraction and inspection (latent_dim = 64) |
| 4.3 | Experiment B: latent_dim = 16 — training + reconstructions |
| 5 | 3-row side-by-side comparison: Original vs Recon-64 vs Recon-16 |
| 6 | Quantitative MSE comparison + combined loss curves |
| 7 | Latent vector summary (shape, min, max, mean, full vector) |
| 8 | Discussion — effect of latent dimension, key takeaway |

---

## 🔭 Future Work

- [ ] Variational Autoencoder (VAE) for generative sampling and interpolation
- [ ] Latent space t-SNE / UMAP visualization coloured by digit label
- [ ] Anomaly detection: measure reconstruction error on out-of-distribution inputs
- [ ] Larger latent dimensions (128, 256) to study the capacity ceiling
- [ ] Use encoder embeddings as features for a downstream digit classifier (frozen encoder + linear head)

---

## 🛠️ Environment

| Component | Details |
|---|---|
| Framework | PyTorch |
| Dataset | SVHN (torchvision) |
| Key libraries | NumPy, Matplotlib, SciPy |
| Hardware | CUDA GPU recommended; CPU fallback supported |

---

**Course:** CIE 555 — Neural Networks and Deep Learning
