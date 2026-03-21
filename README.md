<div align="center">

<img src="assets/alrIEEEna26.png" alt="alrIEEEna26 ML Challenge Banner" width="100%" style="margin-bottom: 20px; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.15);"/>

<h1>IEEE SB alrIEEEna26 ML Challenge</h1>

<p style="color: #2563eb; margin: 15px 0; font-size: 1.1em;">A production-grade multi-class image classification pipeline built for the IEEE SB GEHU alrIEEEna26 ML Challenge. Leverages transfer learning with EfficientNet-B3, advanced augmentation strategies, and Test-Time Augmentation (TTA) to achieve robust classification across 397 classes from 37,000+ training images.</p>

<p style="font-size: 1.2em; color: #1e40af; background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%); padding: 20px; border-radius: 12px; max-width: 800px; margin: 20px auto; line-height: 1.6; border-left: 4px solid #2563eb;">
<b>Macro F1: 0.6440</b> at Epoch 9 | <b>397 Classes</b> | <b>37,287 Train Samples</b> | <b>EfficientNet-B3 + Focal Loss + TTA</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/timm-EfficientNet--B3-00BFFF?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Albumentations-Augmentation-FF6B6B?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Macro_F1-0.6440-10b981?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Classes-397-f59e0b?style=for-the-badge"/>
</p>

</div>

---

## Problem Statement

Image classification at scale is a hard problem — especially when dealing with **397 fine-grained classes**, severe **class imbalance** (34 to 809 samples per class), and a large test set of **24,858 images**. Standard cross-entropy training fails to handle rare classes effectively, and single-pass inference leaves accuracy on the table.

### Dataset Statistics

<div align="center">

| Split | Samples |
|-------|---------|
| Train | 37,287 |
| Test | 24,858 |
| Classes | 397 |
| Min samples/class | 34 |
| Max samples/class | 809 |
| Mean samples/class | ~93.92 |

</div>

---

## Solution

This pipeline addresses the core challenges with a combination of proven deep learning techniques:

- **Transfer Learning** — EfficientNet-B3 pretrained on ImageNet via `timm`, fine-tuned end-to-end
- **Focal Loss + Class Weights** — Handles imbalance by down-weighting easy examples and up-weighting rare classes
- **Strong Augmentation** — Random crops, flips, color jitter, and rotation to improve generalization
- **Mixed Precision Training** — `torch.cuda.amp` for faster training with lower memory
- **Test-Time Augmentation** — Three augmentation views averaged at inference for robustness
- **Early Stopping** — Monitors Macro F1 with patience=5 to prevent overfitting

---

## Project Structure

```
f1-forge-ieeena26/
├── assets/
│   ├── alrIEEEna26.png              # Project banner
│   ├── Pipeline.png                 # ML pipeline diagram
│   ├── WorkFlow.png                 # Training & inference workflow
│   ├── ClassDistribution.png        # EDA — class distribution plot
│   ├── Training.png                 # Training history (loss & F1 curves)
│   └── ConfusionMatrix.png          # Confusion matrix (top 10 classes)
├── alrieeena26-ml-challenge.ipynb   # Main training & inference notebook
├── FINAL.csv                        # Final submission predictions
├── LICENSE                          # MIT License
├── .gitignore                       # Git ignore patterns
└── README.md                        # Project documentation
```

---

## Screenshots

<table>
<tr>
<td width="50%">
  <img src="assets/ClassDistribution.png" width="100%"/>
  <br/>
  <b>Class Distribution — EDA showing per-class sample counts across 397 classes</b>
</td>
<td width="50%">
  <img src="assets/Training.png" width="100%"/>
  <br/>
  <b>Training History — loss curves and Macro/Weighted F1 across epochs</b>
</td>
</tr>
<tr>
<td colspan="2">
  <img src="assets/ConfusionMatrix.png" width="100%"/>
  <br/>
  <b>Confusion Matrix — prediction accuracy across the top 10 most frequent classes</b>
</td>
</tr>
</table>

---

## Pipeline

<div align="center">
  <img src="assets/Pipeline.png" alt="ML Pipeline" width="100%" style="border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.15);"/>
</div>

<br/>

The end-to-end pipeline flows through six stages:

**Data Loading** — CSV-driven dataset with OpenCV image loading and LabelEncoder for 397 classes

**EDA & Class Weights** — Distribution analysis, stratified 85/15 train-val split, inverse-frequency class weights

**Augmentation** — Training uses RandomResizedCrop + HorizontalFlip + ColorJitter + Rotation; validation uses simple resize + normalize

**Model** — EfficientNet-B3 backbone with custom head: `Dropout(0.4) → Linear(in_features → 397)`

**Training** — AdamW optimizer, CosineAnnealingWarmRestarts scheduler, Focal Loss, gradient clipping, AMP, best checkpoint by Macro F1

**Inference** — TTA with 3 views (standard, horizontal flip, center crop from 110% scale), softmax averaging, final CSV export

---

## Workflow

<div align="center">
  <img src="assets/WorkFlow.png" alt="Training & Inference Workflow" width="100%" style="border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.15);"/>
</div>

---

## Model Architecture

<div align="center">

| Component | Detail |
|-----------|--------|
| Backbone | EfficientNet-B3 (pretrained via `timm`) |
| Classifier Head | Dropout(0.4) → Linear(in_features → 397) |
| Input Size | 300 × 300 |
| Device | CUDA (GPU) |

</div>

---

## Training Configuration

<div align="center">

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 32 |
| Epochs | 30 (early stopping at 14) |
| Learning Rate | 3e-4 |
| Optimizer | AdamW (weight_decay=1e-4) |
| Scheduler | CosineAnnealingWarmRestarts (T_0=10, T_mult=2) |
| Loss Function | Focal Loss (gamma=2.0, label_smoothing=0.1) |
| Val Split | 15% stratified |
| Early Stopping Patience | 5 epochs |

</div>

---

## Key Techniques

### Data Augmentation (Training)
- Random Resized Crop (scale 0.8–1.0)
- Horizontal Flip (p=0.5)
- Color Jitter (brightness, contrast, saturation, hue)
- Random Rotation (±15°)
- ImageNet normalization

### Class Imbalance Handling
- Class weights computed as `total_samples / (num_classes × class_count)`
- Weights passed to Focal Loss for hard-example mining

### Test-Time Augmentation (TTA)
Three augmentation views averaged at inference:
1. Standard resize
2. Horizontal flip
3. Center crop from 110% scale

### Training Tricks
- Mixed Precision Training (`torch.cuda.amp`)
- Gradient Clipping (`max_norm=1.0`)
- Best model checkpoint saved by Macro F1

---

## Results

<div align="center">

| Epoch | Train Loss | Val Loss | Macro F1 | Weighted F1 |
|-------|-----------|----------|----------|-------------|
| 1 | 3.6501 | 2.4500 | 0.4836 | 0.5474 |
| 5 | 1.1715 | 2.0802 | 0.6177 | 0.6535 |
| 9 | 0.8224 | 2.0801 | **0.6440** | **0.6855** |
| 14 | 0.9558 | 2.2800 | 0.5921 | 0.6423 |

</div>

> **Best Model:** Epoch 9 — Macro F1: **0.6440**
> Early stopping triggered at Epoch 14

---

## How to Run

### Prerequisites

```bash
pip install torch torchvision timm albumentations opencv-python scikit-learn pandas matplotlib seaborn
```

### Steps

1. **Set the dataset path** in the notebook:
   ```python
   BASE_PATH = '/path/to/ML FINAL DATASET/'
   ```

2. **Run all cells** in `alrieeena26-ml-challenge.ipynb` sequentially.

3. The notebook will:
   - Load and explore the dataset (EDA)
   - Train EfficientNet-B3 with Focal Loss
   - Save the best model as `best_model.pth`
   - Run TTA inference on the test set
   - Generate `FINAL.csv` with predictions

---

## Dependencies

<div align="center">

| Library | Purpose |
|---------|---------|
| `torch` | Deep learning framework |
| `timm` | Pretrained EfficientNet-B3 |
| `albumentations` | Image augmentation |
| `opencv-python` | Image loading |
| `scikit-learn` | Metrics, label encoding, stratified split |
| `pandas` | Data handling |
| `matplotlib` / `seaborn` | Visualization |

</div>

---

<div align="center">

## Team

**Code Catalyst — G-101**
IEEE SB GEHU | alrIEEEna26 ML Challenge

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>

---

**Built with dedication for IEEE SB GEHU alrIEEEna26 ML Challenge**

<img src="https://img.shields.io/badge/Team-Code_Catalyst-2563eb?style=for-the-badge"/>
<img src="https://img.shields.io/badge/IEEE_SB-GEHU-FF6B6B?style=for-the-badge"/>

</div>
