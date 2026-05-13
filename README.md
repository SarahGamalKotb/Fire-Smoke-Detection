# 🔥 Fire & Smoke Detection
### Image Processing & Computer Vision — Final Project | Spring 2026

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras)
![Colab](https://img.shields.io/badge/Google%20Colab-GPU-yellow?logo=googlecolab)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project builds and evaluates two deep learning pipelines for **Fire and Smoke Detection** from images:

- ✅ **CNN from Scratch** — custom architecture trained end-to-end
- ✅ **ResNet50 Transfer Learning** — pretrained backbone with manually built custom head

The goal is to classify images into **3 classes**:
| Class | Label | Description |
|-------|-------|-------------|
| 🔥 Fire | 0 | Images containing visible fire flames |
| 💨 Smoke | 1 | Images containing smoke clouds |
| ✅ Normal | 2 | Images with no fire or smoke |

---

## 📂 Repository Structure

```
Fire-Smoke-Detection/
│
├── notebooks/
│   └── Project_Fire&Smoke_Detection.ipynb   ← Main Colab notebook
│
├── results/
│   ├── confusion_matrix_cnn.png
│   ├── confusion_matrix_resnet.png
│   ├── training_curves_cnn.png
│   └── comparison_chart.png
│
├── README.md
└── requirements.txt
```

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| **Name** | Fire and Smoke Detection Dataset |
| **Source** | [Kaggle — hussainnasirkhan](https://www.kaggle.com/datasets/hussainnasirkhan/fire-and-smoke-detection-dataset) |
| **Type** | Natural / Real-World Images |
| **Train** | 13,423 images |
| **Validation** | 1,277 images |
| **Test** | 637 images |
| **Resolution** | 1920 × 1080 px (Full HD) |
| **Annotation** | YOLO format (.txt files) |
| **License** | MIT |

---

## ⚙️ Preprocessing Pipeline

| Step | Details |
|------|---------|
| **Resize** | 1920×1080 → 224×224 px using `cv2.resize()` |
| **Normalize** | Pixel values `[0, 255]` → `[0, 1]` (divide by 255.0) |
| **Augmentation** | Rotation ±20°, Horizontal Flip, Zoom ±15%, Width/Height Shift ±10% |
| **Batch Loading** | `tf.data.Dataset` — batch=32 with prefetch (memory efficient) |

> ⚠️ Augmentation applied to **training set only** — validation and test sets use rescaling only.

---

## 🧠 Model Architectures

### Model 1 — CNN from Scratch

```
Input (224×224×3)
    ↓
Conv2D(32) + BatchNorm + ReLU + MaxPool    →  (112×112×32)
Conv2D(64) + BatchNorm + ReLU + MaxPool    →  (56×56×64)
Conv2D(128) + BatchNorm + ReLU + MaxPool   →  (28×28×128)
Conv2D(256) + BatchNorm + ReLU + MaxPool   →  (14×14×256)
    ↓
Flatten
Dense(256) + BatchNorm + ReLU + Dropout(0.5)
Dense(128) + ReLU + Dropout(0.3)
Dense(3, softmax)   ←  Output: Fire / Smoke / Normal
```

- **Total Parameters:** 13,269,955 (50.62 MB)

---

### Model 2 — ResNet50 Transfer Learning (Built Manually)

```
Phase 1 — Freeze base, train head only:
    ResNet50 (frozen, include_top=False)
        ↓
    GlobalAveragePooling2D
    Dense(256) + Dropout(0.5)
    Dense(128) + Dropout(0.3)
    Dense(3, softmax)
    lr = 0.001 — 10 epochs

Phase 2 — Unfreeze last 30 layers, fine-tune:
    lr = 1e-5 — up to 10 more epochs
```

- **Total Parameters:** 24,145,539 (92.11 MB)

---

## 📈 Results

### CNN from Scratch

| Metric | Overall | Fire | Smoke |
|--------|---------|------|-------|
| Accuracy | **82.73%** | — | — |
| Precision | 82.60% | 86% | 77% |
| Recall | 82.73% | 86% | 77% |
| F1-Score | 82.66% | 86% | 77% |

### ResNet50 Transfer Learning

| Metric | Overall | Fire | Smoke |
|--------|---------|------|-------|
| Accuracy | **78.34%** | — | — |
| Precision | 78.13% | 82% | 72% |
| Recall | 78.34% | 83% | 70% |
| F1-Score | 78.23% | 83% | 71% |

---

## 🏆 Model Comparison

| Metric | CNN Scratch | ResNet50 | Winner |
|--------|-------------|----------|--------|
| Accuracy | 82.73% | 78.34% | **CNN ✓** |
| F1-Score | 82.66% | 78.23% | **CNN ✓** |
| Training Time | 15.5 min | 27.6 min | **CNN ✓** |
| Parameters | 13.2M | 24.1M | **CNN ✓** |

> 💡 **Key Finding:** CNN from Scratch outperformed ResNet50 in ALL metrics.
> With 13,000+ domain-specific images, training from scratch is more effective than
> transfer learning from ImageNet (tuned for general objects, not fire/smoke).

---

## 🚀 How to Run

### Option 1 — Google Colab (Recommended)

1. Open the notebook: [`notebooks/Project_Fire&Smoke_Detection.ipynb`](notebooks/Project_Fire&Smoke_Detection.ipynb)
2. Set runtime to **T4 GPU**: `Runtime → Change runtime type → T4 GPU`
3. Run all cells in order

### Option 2 — Local Setup

```bash
# Clone the repo
git clone https://github.com/SarahGamalKotb/Fire-Smoke-Detection.git
cd Fire-Smoke-Detection

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook notebooks/Project_Fire&Smoke_Detection.ipynb
```

---

## 📦 Requirements

```
tensorflow>=2.12
keras
opencv-python
numpy
matplotlib
scikit-learn
seaborn
kaggle
tqdm
Pillow
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 👩‍💻 Author

**Sarah Gamal Kotb**
**Ahd Mohamed El-Azeb**
**Rana Mohamed Hamdy**
Department of Computer Science Technology
Image Processing 
Instructor: Eng. Hend Adel Ahmed

---

## 📄 License

This project is licensed under the MIT License.
Dataset License: MIT — [Kaggle Dataset](https://www.kaggle.com/datasets/hussainnasirkhan/fire-and-smoke-detection-dataset)
