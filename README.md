# MIRATE-TextDetection
# MIRATE: Minesweeper-Inspired Risk-Aware Text-Region Expansion

<p align="center">
  <img src="assets/mirate_banner.png" alt="MIRATE Banner" width="800"/>
</p>

<p align="center">
  <a href="https://arxiv.org/"><img src="https://img.shields.io/badge/Paper-arXiv-red.svg"/></a>
  <a href="https://github.com/shilpi0812/MIRATE-TextDetection"><img src="https://img.shields.io/badge/GitHub-MIRATE-blue.svg"/></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg"/></a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-green.svg"/>
  <img src="https://img.shields.io/badge/PyTorch-1.10%2B-orange.svg"/>
</p>

---

## 📖 Abstract

Arbitrary-shaped scene text detection remains challenging due to complex text geometries, non-uniform character spacing between instances, and ambiguous boundaries. Existing regression- or segmentation-based approaches often struggle to precisely localize text boundaries, leading to boundary leakage or fragmented detections.

We propose **MIRATE** — a **M**inesweeper-**I**nspired **R**isk-**A**ware **T**ext-**R**egion **E**xpansion framework that explicitly **decouples text interior discovery from boundary stopping**. MIRATE employs a dual-head network to predict complementary **saliency** and **boundary risk** maps, which guide a deterministic region expansion process that halts precisely at high-risk boundaries. This design enables tight and interpretable instance extraction without direct boundary regression.

Extensive experiments on multiple **multilingual benchmarks** demonstrate that MIRATE achieves competitive detection performance while consistently improving boundary tightness and polygon quality.

> **Keywords:** Scene text detection, arbitrary-shaped text, region expansion, risk-aware segmentation, multilingual curved text, tight bounding polygon

---

## 🎮 The Minesweeper Analogy

MIRATE reimagines scene text detection as a **Minesweeper game**:

| Minesweeper Concept | Scene Text Analogy | MIRATE Implementation |
|---|---|---|
| Hidden Mine | True text boundary pixel | High value in risk map → expansion halts |
| Safe Cell | Text interior pixel | Low risk + high saliency → confidently expanded |
| Number Clue | Local boundary probability | Learned risk map from deep features |
| Flag | High-risk frontier pixel | Prevents leakage into background |
| Cascaded Reveal | Rapid expansion in safe regions | Multi-seed BFS growth |
| Minefield Grid | 8-connected pixel graph | Adaptive edge weights from deep/color/stroke similarity |
| Game Goal | Reveal safe cells without mines | Grow tight instance masks without boundary violation |

---

## 🏗️ Architecture Overview

```
Input Image (640×640)
       │
  ResNet-50 Backbone
  (C3, C4, C5 stages)
       │
  Feature Pyramid Network (FPN)
  (multi-scale fusion → 80×80×256)
       │
  ┌────┴────┐
  │         │
Saliency  Risk Head
  Head     │
  │        │
  └────┬───┘
       │
Distributed Seed Generation
       │
Minesweeper Risk-Aware BFS Expansion
       │
Polygon Refinement
(Douglas-Peucker + Cubic Bézier)
       │
  Text Polygons {P₁, ..., Pₙ}
```

### Key Components

1. **Dual-Head Network** — Saliency head for text interior discovery; Risk head for boundary probability estimation
2. **Distributed Seed Generation** — Grid-based sampling (stride=22) with high-confidence filtering (S > 0.71) and minimum inter-seed distance (35 px)
3. **Risk-Aware BFS Expansion** — Breadth-first region growth that halts at high-risk pixels (R > 0.48)
4. **Polygon Refinement** — Douglas-Peucker simplification (ε = 0.5% of perimeter) + Cubic Bézier smoothing

---

## 📊 Results

### Detection Performance on Multiple Benchmarks

| Dataset | Precision (%) | Recall (%) | F-score (%) | Tightness Ratio |
|---|---|---|---|---|
| Total-Text | 88.4 | 85.2 | 86.8 | 1.09 |
| CTW1500 | 87.6 | 84.8 | 86.2 | 1.08 |
| ICDAR 2015 | 89.1 | 86.3 | 87.7 | 1.10 |
| MSRA-TD500 | 88.9 | 85.7 | 87.3 | 1.11 |
| ICDAR 2019-ArT | 90.2 | 87.6 | 88.9 | 1.07 |

### Ablation: Effect of Risk-Aware Halting

| Configuration | P (%) | R (%) | F (%) | TR | Boundary-F |
|---|---|---|---|---|---|
| No expansion (raw saliency) | 84.1 | 82.7 | 83.4 | 1.32 | 78.1 |
| Expansion without risk | 86.9 | 85.4 | 86.1 | 1.28 | 80.6 |
| Fixed-radius expansion | 87.3 | 85.1 | 86.2 | 1.21 | 82.4 |
| **Risk-aware expansion (ours)** | **90.2** | **87.6** | **88.9** | **1.07** | **89.0** |

**Inference Speed:** 22 FPS on a single NVIDIA RTX 4090 GPU

---

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.8
- PyTorch ≥ 1.10
- CUDA ≥ 11.1 (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/shilpi0812/MIRATE-TextDetection.git
cd MIRATE-TextDetection

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.5.0
numpy>=1.21.0
scipy>=1.7.0
Pillow>=8.3.0
shapely>=1.8.0
tqdm>=4.62.0
pyyaml>=5.4.0
```

---

## 📂 Repository Structure

```
MIRATE-TextDetection/
├── configs/
│   └── mirate_config.yaml          # Training/inference configuration
├── models/
│   ├── __init__.py
│   ├── backbone.py                 # ResNet-50 backbone
│   ├── fpn.py                      # Feature Pyramid Network
│   ├── dual_head.py                # Saliency + Risk dual-head
│   └── mirate.py                   # Full MIRATE model
├── utils/
│   ├── __init__.py
│   ├── seed_generation.py          # Distributed seed generation
│   ├── expansion.py                # Minesweeper BFS expansion
│   ├── polygon_refinement.py       # Douglas-Peucker + Bézier smoothing
│   ├── loss.py                     # Combined BCE + Dice + MSE loss
│   └── dataset.py                  # Dataset loading utilities
├── scripts/
│   ├── prepare_data.py             # Dataset preparation scripts
│   └── evaluate.py                 # Evaluation metrics
├── train.py                        # Training entry point
├── detect.py                       # Inference entry point
├── requirements.txt
└── README.md
```

---

## 🏋️ Training

### 1. Prepare Datasets

Download the following datasets and organize them under `data/`:

- [ICDAR 2019-ArT](https://rrc.cvc.uab.es/?ch=14) (training)
- [Total-Text](https://github.com/cs-chan/Total-Text-Dataset)
- [CTW1500](https://github.com/Yuliang-Liu/Curve-Text-Detector)
- [ICDAR 2015](https://rrc.cvc.uab.es/?ch=4)
- [MSRA-TD500](http://www.iapr-tc11.org/mediawiki/index.php/MSRA_Text_Detection_500_Database_(MSRA-TD500))

```
data/
├── ICDAR2019_ArT/
│   ├── train_images/
│   └── train_labels.json
├── total_text/
├── CTW1500/
├── ICDAR2015/
└── MSRA_TD500/
```

### 2. Configure Training

Edit `configs/mirate_config.yaml` to set dataset paths, hyperparameters, etc.

### 3. Start Training

```bash
# Train on ICDAR 2019-ArT (default)
python train.py --config configs/mirate_config.yaml

# Resume from checkpoint
python train.py --config configs/mirate_config.yaml --resume checkpoints/epoch_400.pth

# Multi-GPU training
python -m torch.distributed.launch --nproc_per_node=4 train.py --config configs/mirate_config.yaml
```

**Training Configuration:**
- Optimizer: AdamW, initial lr = 1×10⁻⁴ → 1×10⁻⁵ (after epoch 400)
- Batch size: 6
- Epochs: 600
- Input resolution: 640×640
- Augmentation: random rotation, scaling, cropping, color jittering

---

## 🔍 Inference

### Single Image

```bash
python detect.py --image path/to/image.jpg --weights checkpoints/mirate_best.pth
```

### Directory of Images

```bash
python detect.py --input_dir path/to/images/ --output_dir results/ --weights checkpoints/mirate_best.pth
```

### Python API

```python
from models.mirate import MIRATE
import cv2

# Load model
model = MIRATE.from_pretrained('checkpoints/mirate_best.pth')
model.eval()

# Run inference
image = cv2.imread('path/to/image.jpg')
polygons = model.detect(image)

# polygons: list of Nx2 numpy arrays (text polygon vertices)
for poly in polygons:
    cv2.polylines(image, [poly.astype(int)], True, (0, 255, 0), 2)

cv2.imwrite('result.jpg', image)
```

---

## ⚙️ Key Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Input resolution | 640×640 | Fixed input image size |
| Saliency threshold (S_thr) | 0.71 | Minimum saliency for seed acceptance |
| Risk halting threshold (R_thr) | 0.48 | Maximum risk before expansion halts |
| Seed grid stride | 22 px | Grid sampling stride for seeds |
| Min inter-seed distance | 35 px | Minimum distance between seeds |
| Min region area | 400 px² | Minimum area to keep an instance |
| Max expansion steps | 600 | Maximum BFS steps per seed |
| Risk loss weight (λ) | 0.3 | Weight of risk supervision in total loss |
| DP tolerance | 0.5% × perimeter | Douglas-Peucker epsilon |

---

## 📐 Loss Function

The total training loss combines three terms:

```
L_total = L_BCE(S, G) + L_Dice(S, G) + λ · L_MSE(R, R_target)
```

Where:
- **L_BCE** — Binary Cross-Entropy for pixel-wise text/non-text classification
- **L_Dice** — Dice loss for maximizing region overlap (robust to class imbalance)
- **L_MSE** — Mean Squared Error for risk supervision (boundary pixels → R=1, interior → R=0)
- **λ = 0.3** — Risk loss weight

---

## 📝 Citation

If you find MIRATE useful in your research, please cite:

```bibtex
@article{mirate2026,
  title     = {MIRATE: Minesweeper-Inspired Risk-Aware Text-Region Expansion for Arbitrary-Shaped Scene Text Detection},
  author    = {Shilpi and Anurag and others},
  journal   = {IAENG},
  year      = {2026}
}
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

We thank the authors of [DB++](https://github.com/MhLiao/DB), [PSENet](https://github.com/whai362/PSENet), and [FCENet](https://github.com/open-mmlab/mmocr) for their open-source implementations. Backbone weights are initialized from [torchvision ResNet-50](https://pytorch.org/vision/stable/models.html).
