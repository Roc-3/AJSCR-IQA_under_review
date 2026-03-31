# Advancing Image Quality Assessment via Adaptive Joint Semantic-Coherent Feature Representation and Refinement

> **📌 Status: Under Review**

[![Python](https://img.shields.io/badge/Python-3.8-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-orange.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-green.svg)](https://developer.nvidia.com/cuda-toolkit)

## 📋 Table of Contents

- [Introduction](#introduction)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
  - [Training](#training)
  - [Cross-Dataset Evaluation](#cross-dataset-evaluation)
  - [Single Distortion Type Evaluation](#single-distortion-type-evaluation)
- [Model Checkpoints](#model-checkpoints)
- [Results](#results)
- [Citation](#citation)
- [Contact](#contact)

## 🎯 Introduction

This repository provides the **official PyTorch implementation** of the paper:

> **"Advancing Image Quality Assessment via Adaptive Joint Semantic-Coherent Feature Representation and Refinement"**
>
> *Currently under review.*

### Architecture Overview

![Architecture of the proposed network](arch.png)

*Fig. The framework of the proposed method.*

## 🛠️ Installation

### Prerequisites

- *NVIDIA GPU with CUDA support (recommended: RTX 3090 with 24GB VRAM)*
- *Python 3.8+*
- *CUDA 11.8 (recommended)*
- *Anaconda or Miniconda*

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/MANIQA_CATA.git
cd MANIQA_CATA
```

### Step 2: Create Conda Environment

```bash
conda create -n MANIQA_CATA python=3.8 -y
conda activate MANIQA_CATA
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Core dependencies include:**

- PyTorch 2.4.1 + CUDA 11.8
- torchvision
- numpy, scipy
- timm
- einops
- tensorboard
- thop (for FLOPs computation)
- tqdm

## 🧩 Dataset Preparation

### Supported Datasets

This project supports the following IQA datasets:

| Dataset             | Images                          | Type      | Download Link                                                    |
| ------------------- | ------------------------------- | --------- | ---------------------------------------------------------------- |
| **LIVE**      | 29 reference + 779 distorted    | Synthetic | [Link](https://live.ece.utexas.edu/research/quality/subjective.htm) |
| **CSIQ**      | 30 reference + 866 distorted    | Synthetic | [Link](http://vision.okstate.edu/csiq)                              |
| **TID2013**   | 25 reference + 3000 distorted   | Synthetic | [Link](http://www.ponomarenko.info/tid2013.htm)                     |
| **KADID-10k** | 81 reference + 10,125 distorted | Synthetic | [Link](http://database.mmsp-kn.de/kadid-10k-database.html)          |
| **LIVE-C**    | 1,162 images                    | Authentic | [Link](https://live.ece.utexas.edu/research/ChallengeDB/index.html) |
| **KonIQ-10k** | 10,073 images                   | Authentic | [Link](http://database.mmsp-kn.de/koniq-10k-database.html)          |
| **SPAQ**      | 11,125 images                   | Authentic | [Link](https://github.com/h4nwei/SPAQ)                              |

### Directory Structure

The project uses a two-level directory structure:

#### 1. Dataset Images (stored in `../all_dataset/`)

Download and organize the actual dataset images in the parent directory:

```
../all_dataset/
├── live/                          # LIVE dataset
├── LIVEC/
│   └── Images/                    # 1,162 authentically distorted images
├── tid2013/
│   └── distorted_images/          # 3,000 distorted images
├── CSIQ/
│   └── dist_imgs/                 # Distorted images
├── KADID-10K/
│   └── images/                    # 10,125 images
├── KonIQ-10K/
│   └── 1024x768/                  # 10,073 images
└── SPAQ/
    └── TestImage/                 # 11,125 images
```

#### 2. Data Processing Scripts (in `data/`)

The `data/` folder in the project contains dataset-specific processing scripts and label files:

```
data/
├── CSIQ/
│   ├── csiq.py               # CSIQ dataset loader
│   └── csiq_label.txt        # Image paths and quality scores
├── livec/
│   ├── livec.py              # LIVEC dataset loader
│   └── livec_label.txt       # Image paths and MOS scores
├── tid2013/
│   ├── tid2013.py            # TID2013 dataset loader
│   └── tid2013_label.txt     # Image paths and MOS scores
├── koniq10k/
│   ├── koniq10k.py           # KonIQ-10k dataset loader
│   └── koniq10k_label.txt
├── kadid10k/
│   ├── kadid10k.py           # KADID-10k dataset loader
│   └── kadid10k_label.txt
├── spaq/
│   ├── spaq.py               # SPAQ dataset loader
│   └── spaq_label.txt
└── live/
    ├── live.py               # LIVE dataset loader
    └── live_label.txt
```

**Note:** Each label file should be a text file with the following format:

```
<image_name> <quality_score>
```

**Example:**

```
158.bmp 79.416667
159.bmp 73.834437
```

## 🚀 Usage

### Training

#### Single Dataset Training

To train the model on a specific dataset, edit the `dataset_name` field in `train_maniqa.py`:

```python
config = Config({
    "dataset_name": "livec",  # Options: livec, tid2013, koniq10k, spaq, csiq, kadid10k
    ...
})
```

Then run:

```bash
python train_maniqa.py
```

**Key training parameters:**

| Parameter         | Default      | Description                     |
| ----------------- | ------------ | ------------------------------- |
| `dataset_name`  | `koniq10k` | Target dataset for training     |
| `batch_size`    | `7`        | Training batch size             |
| `learning_rate` | `1e-5`     | Initial learning rate           |
| `weight_decay`  | `1e-5`     | Weight decay for Adam optimizer |
| `n_epoch`       | `200`      | Total training epochs           |
| `crop_size`     | `224`      | Input image crop size           |
| `patch_size`    | `8`        | ViT patch size                  |
| `embed_dim`     | `768`      | Embedding dimension             |
| `num_heads`     | `[4, 4]`   | Number of attention heads       |
| `window_size`   | `4`        | Window size for attention       |
| `depths`        | `[2, 2]`   | Depth of transformer blocks     |
| `num_tab`       | `2`        | Number of TAB modules           |
| `scale`         | `0.8`      | Scale factor                    |
| `prob_aug`      | `0.7`      | Data augmentation probability   |

**Training features:**

- Automatically creates output directories for checkpoints and logs
- Saves best model based on SRCC + PLCC
- Supports TensorBoard for training visualization
- Computes and logs model parameters and FLOPs

#### Monitor Training Progress

Use TensorBoard to visualize training metrics (Loss, SRCC, PLCC):

```bash
tensorboard --logdir=output_<dataset>_cate_DPAM_GDD_11/<dataset_name>
```

### Cross-Dataset Evaluation

Evaluate the model's generalization ability by training on one dataset and testing on another:

Edit the `train_dataset` and `test_dataset` fields in `cross_dataset.py`:

```python
config = Config({
    "train_dataset": "koniq10k",  # Source dataset
    "test_dataset": "spaq",       # Target dataset
    ...
})
```

Then run:

```bash
python cross_dataset.py
```

This script supports all cross-dataset combinations, such as:

- CSIQ → LIVE, LIVE-C, TID2013
- TID2013 → CSIQ, LIVE, LIVE-C
- LIVE-C → CSIQ, LIVE, TID2013
- KonIQ-10k → LIVE-C, SPAQ
- etc.

Results will be saved in `output_<source>2<target>_cata_DPAM_GDD_1/`.

### Single Distortion Type Evaluation

Evaluate model performance on individual distortion types:

```bash
# For CSIQ dataset distortion types
python single_csiq_type.py

# For TID2013 dataset distortion types
python single_tid_type.py
```

Results will be saved in `all_result_singletype/`.

## 💾 Model Checkpoints

Pre-trained model checkpoints will be available after the paper is accepted. They will include:

- ✅ Single-dataset models (LIVE-C, TID2013, KonIQ-10k, CSIQ, KADID-10k, SPAQ)
- ✅ Cross-dataset models
- ✅ Single-distortion-type models

**Download links:** Coming soon

## 📊 Results

### Performance on Individual Datasets

![Results on individual datasets](indi_res.png)

## 📖 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{MANIQA_CATA,
  title={Advancing Image Quality Assessment via Adaptive Joint Semantic-Coherent Feature Representation and Refinement},
  journal={IEEE Transactions on Multimedia (Under Review)},
  year={2025}
}
```

*Full citation will be updated upon paper acceptance.*

## 📧 Contact

For questions and discussions, please:

- Open an issue on GitHub
- Contact: [yuting_xiao@yeah.net]

## 🔄 Updates

- **2025-03**: Initial code release

---

**Star ⭐ this repository if you find it helpful!**
