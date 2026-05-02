# 🔥 Fire and Smoke Detection using Deep Learning

## 📌 Project Overview

This project applies Computer Vision and Deep Learning techniques to detect **Fire**, **Smoke**, and **Normal scenes** from images.
Two approaches were implemented and compared:

* CNN built **from scratch**
* Transfer Learning using **ResNet50**

---

## 📂 Dataset

* Source: Kaggle — Fire and Smoke Detection Dataset
* Total Images:

  * Train: 13,423
  * Validation: 1,277
  * Test: 637
* Classes:

  * 🔥 Fire (0)
  * 💨 Smoke (1)
  * ✅ Normal (2)

---

## ⚙️ Preprocessing

* Resize images to **224 × 224**
* Normalize pixel values to **[0, 1]**
* Handle corrupted images
* Extract labels from YOLO `.txt` files

### Data Augmentation (Training Only)

* Rotation
* Horizontal Flip
* Zoom
* Width & Height Shift

---

## 🧠 Models

### 1️⃣ CNN from Scratch

* Conv2D + BatchNorm + ReLU + MaxPooling
* Fully Connected Layers with Dropout
* Output: Softmax (3 classes)

### 2️⃣ ResNet50 (Transfer Learning)

* Pretrained on ImageNet (without top layer)
* Custom head added manually:

  * GlobalAveragePooling
  * Dense layers + Dropout
* Two phases:

  * Freeze base model
  * Fine-tune last layers

---

## 📊 Results

| Metric        | CNN Scratch | ResNet50 |
| ------------- | ----------- | -------- |
| Accuracy      | 82.73%      | 78.34%   |
| Precision     | 82.60%      | 78.13%   |
| Recall        | 82.73%      | 78.34%   |
| F1-Score      | 82.66%      | 78.23%   |
| Training Time | 15.5 min    | 27.6 min |

🏆 **Best Model: CNN from Scratch**

---

## 📈 Evaluation

* Accuracy, Precision, Recall, F1-Score
* Confusion Matrix
* Training & Validation Curves

---

## 💡 Key Insights

* Fire images are dominated by **red/orange colors**
* Smoke is harder to detect due to unclear boundaries
* CNN from scratch outperformed ResNet50 due to domain-specific learning

---

## 🚀 Future Work

* Improve Normal class balance
* Try object detection (YOLO)
* Deploy using Flask or Streamlit

---

## 🛠️ Tools & Technologies

* Python
* TensorFlow / Keras
* OpenCV
* NumPy / Matplotlib / Seaborn

---

## 👩‍💻 Author

**Sarah Gamal Kotb**

---

## 🔗 GitHub Repository

https://github.com/SarahGamalKotb/Fire-Smoke-Detection
