# 🏆 IEEE SB alrIEEEna26 ML Challenge
### Team: Code Catalyst (G-101)

---

## 📌 Overview

A multi-class image classification solution built for the **IEEE SB GEHU alrIEEEna26 ML Challenge**. The pipeline leverages transfer learning with **EfficientNet-B3**, advanced augmentation strategies, and Test-Time Augmentation (TTA) to achieve robust classification across **397 classes**.

---

## 📊 Dataset

| Split | Samples |
|-------|---------|
| Train | 37,287  |
| Test  | 24,858  |
| Classes | 397   |

**Class Distribution Stats:**
- Min samples per class: 34
- Max samples per class: 809
- Mean samples per class: ~93.92

---

## 🏗️ Model Architecture

| Component | Detail |
|-----------|--------|
| Backbone | `EfficientNet-B3` (pretrained via `timm`) |
| Classifier Head | Dropout(0.4) → Linear(in_features → 397) |
| Input Size | 300 × 300 |
| Device | CUDA (GPU) |

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 32 |
| Epochs | 30 (early stopping at 14) |
| Learning Rate | 3e-4 |
| Optimizer | AdamW (weight_decay=1e-4) |
| Scheduler | CosineAnnealingWarmRestarts (T_0=10, T_mult=2) |
| Loss Function | Focal Loss (γ=2.0, label_smoothing=0.1) |
| Val Split | 15% stratified |
| Early Stopping Patience | 5 epochs |

---

## 🔧 Key Techniques

### Data Augmentation (Training)
- Random Resized Crop (scale 0.8–1.0)
- Horizontal Flip (p=0.5)
- Color Jitter (brightness, contrast, saturation, hue)
- Random Rotation (±15°)
- ImageNet normalization

### Class Imbalance Handling
- **Class Weights** computed as `total_samples / (num_classes × class_count)`
- Weights passed to **Focal Loss** for hard-example mining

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

## 📈 Results

| Epoch | Train Loss | Val Loss | Macro F1 | Weighted F1 |
|-------|-----------|----------|----------|-------------|
| 1     | 3.6501    | 2.4500   | 0.4836   | 0.5474      |
| 5     | 1.1715    | 2.0802   | 0.6177   | 0.6535      |
| 9     | 0.8224    | 2.0801   | **0.6440** | **0.6855** |
| 14    | 0.9558    | 2.2800   | 0.5921   | 0.6423      |

> ✅ **Best Model:** Epoch 9 — Macro F1: **0.6440**  
> ⛔ Early stopping triggered at Epoch 14

---

## 📁 Project Structure

```
f1-forge-ieeena26/
├── alrieeena26-ml-challenge.ipynb   # Main training & inference notebook
├── FINAL.csv                        # Final submission predictions
├── ML.png                           # Project/challenge image
└── README.md
```

---

## 🚀 How to Run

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

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| `torch` | Deep learning framework |
| `timm` | Pretrained EfficientNet-B3 |
| `albumentations` | Image augmentation |
| `opencv-python` | Image loading |
| `scikit-learn` | Metrics, label encoding, stratified split |
| `pandas` | Data handling |
| `matplotlib` / `seaborn` | Visualization |

---

## 👥 Team

**Code Catalyst — G-101**  
IEEE SB GEHU | alrIEEEna26 ML Challenge

---

## 📄 License

This project is submitted as part of a competitive ML challenge. All rights reserved by the team.
