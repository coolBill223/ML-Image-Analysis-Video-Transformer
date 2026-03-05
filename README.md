# Cardiac Motion Regression Using Segmentation Masks and Video Vision Transformer

University of Virginia
ECE 4501 / CS 4501 - Machine Learning in Image Analysis

Authors:
Kun Lu
Yi Ping
Zikun Wang
Zhirui Zhou

---

## Project Overview

This project studies **cardiac motion regression** from cine MRI sequences.

Instead of using raw MRI images, we use **segmentation masks of the myocardium** as inputs and predict a **126-dimensional TOS (Target of Interest) curve** representing cardiac motion over time. 

We compare two approaches:

* CNN + Temporal Transformer baseline
* ViViT (Video Vision Transformer)

The goal is to evaluate whether transformer-based video models provide advantages for modeling cardiac motion.

---

## Dataset

Each sample contains:

* 25-frame cine MRI sequence
* 25 corresponding myocardium segmentation masks
* One **126-dimensional TOS curve**

The masks isolate the myocardium and remove background noise so the model focuses on heart motion patterns. 

Input shape:

```
25 × 1 × 80 × 80
```

Output:

```
126-dimensional regression curve
```

---

## Models

### 1. CNN + Temporal Transformer (Baseline)

Pipeline:

```
Frame CNN → Temporal Transformer → MLP → TOS curve
```

Steps:

1. CNN extracts spatial features from each frame
2. Transformer models temporal dependencies
3. MLP predicts the 126-dimensional curve

This lightweight model provides a strong baseline.

---

### 2. ViViT (Video Vision Transformer)

Pipeline:

```
Patch Embedding → Spatial Transformer → Temporal Transformer → MLP → TOS curve
```

Advantages:

* captures long-range spatial relationships
* models temporal motion more effectively
* compatible with transformer pretraining

---

## Training Setup

Framework: **PyTorch**

Loss Function: **Mean Squared Error (MSE)**

Optimizer: **Adam**

Learning Rate:

```
1e-4
```

Epochs:

```
40
```

Dataset split:

```
70% training
15% validation
15% testing
```

---

## Results

Both models converge quickly.

| Model        | Train MSE | Validation MSE | Validation MAE |
| ------------ | --------- | -------------- | -------------- |
| CNN Baseline | ~220      | ~240           | ~9.3           |
| ViViT        | ~220      | ~240           | ~9.3           |

The predicted TOS curves capture the overall **rise–peak–fall pattern**, but tend to underestimate peak values. 

Key observation:

> ViViT does **not significantly outperform** the CNN baseline on this dataset.

Possible reasons:

* limited dataset size
* smooth target curves
* reduced information in segmentation masks

---

## Repository Structure

```
project/
│
├── ML_Image_Analysis_Video_Transformer.ipynb
├── MLIA_Project_Presentation.pdf
├── Project_Final_Report.pdf
├── Video_Transformer_Colab_Implementation.pdf
└── README.md
```

---

## How to Run

Install dependencies:

```
pip install torch torchvision numpy matplotlib
```

Upload dataset file:

```
2023-11-15-cine-myo-masks-and-TOS.npy
```

Run the notebook:

```
ML_Image_Analysis_Video_Transformer.ipynb
```

---

## Future Work

Possible improvements:

* train on larger datasets
* experiment with different loss functions
* incorporate raw MRI images instead of masks
* explore hybrid CNN-Transformer architectures

---

## Acknowledgment

This project was completed for:

**UVA ECE / CS 4501 – Machine Learning in Image Analysis**
