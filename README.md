# Chest X-Ray Pneumonia Detection

A deep learning project that detects **pneumonia from chest X-ray images** using three progressively more powerful models — from a custom CNN baseline to a fine-tuned DenseNet121 achieving **99% validation accuracy** and **0.9992 AUC**.

---

## Overview

Pneumonia is a life-threatening respiratory infection that causes ~2.5 million deaths per year. Automated screening from chest X-rays can help radiologists prioritise urgent cases and extend diagnostic capacity in under-resourced settings.

This project compares three approaches on the Kaggle [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset:

| Model | Strategy | Trainable Params | Val AUC | Val Accuracy |
|---|---|---|---|---|
| Baseline CNN | Custom architecture from scratch | ~101 K | 0.9747 | 93 % |
| DenseNet121 (head only) | Frozen ImageNet backbone + new head | ~1 K | 0.9932 | 95 % |
| **DenseNet121 (fine-tuned)** | Full model fine-tuning at low LR | ~7 M | **0.9992** | **99 %** |

---

## Dataset

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Train (re-split) | 863 | 3,285 | **4,148** |
| Val (re-split) | 216 | 821 | **1,037** |
| Test (original) | 234 | 390 | **624** |

- **Source:** [Paul Mooney — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Image type:** JPEG, grayscale chest X-rays, resized to 224 × 224
- **Imbalance:** ~3:1 pneumonia-heavy → handled with inverse-frequency class weights
- **Re-split rationale:** The original val folder contains only 16 images (0.3 % of data), so train + val are merged and re-split 80 / 20 with stratification.

---

## Models

### 1. Baseline CNN

A lightweight custom convolutional network:

```
Input (224×224×3)
→ Conv2D(32) + MaxPool
→ Conv2D(64) + MaxPool
→ Conv2D(128) + MaxPool
→ GlobalAveragePooling
→ Dense(128, relu) + Dropout(0.3)
→ Dense(1, sigmoid)
```

Trained for up to 15 epochs with early stopping on validation AUC.

---

### 2. DenseNet121 — Transfer Learning (Head Only)

- Loads DenseNet121 pre-trained on ImageNet (`include_top=False`)
- Backbone frozen entirely
- New head: `GlobalAveragePooling → Dense(128, relu) → Dense(1, sigmoid)`
- Uses `tf.keras.applications.densenet.preprocess_input` (no manual /255)
- Trained for 10 epochs at LR = 1e-3

---

### 3. DenseNet121 — Fine-Tuned

- Unfreezes the full DenseNet backbone (BatchNorm layers kept frozen to preserve running statistics)
- Re-compiled at LR = 1e-5 to avoid catastrophic forgetting
- Fine-tuned for 5 epochs on top of the head-only checkpoint

---

## Results

### Validation Set — Threshold Sweep

| Model | Threshold | TN | FP | FN | TP | AUC |
|---|---|---|---|---|---|---|
| Baseline CNN | 0.5 | 251 | 19 | 57 | 720 | 0.97 |
| Baseline CNN | 0.3 | 234 | 36 | 36 | 741 | 0.97 |
| DenseNet Head | 0.3 | 251 | 19 | 23 | 754 | 0.99 |
| DenseNet Head | 0.4 | 255 | 15 | 27 | 750 | 0.99 |
| DenseNet Head | 0.5 | 261 | 9 | 31 | 746 | 0.99 |
| **Fine-tuned (t=0.3)** | **0.3** | **261** | **9** | **4** | **773** | **0.9992** |

> In clinical screening, **False Negatives (missed pneumonia)** are far more costly than False Positives. A threshold of 0.3 maximises recall at the expense of a small precision drop — an appropriate trade-off for this domain.

### Test Set — Final Model (Fine-Tuned DenseNet, t=0.3)

| Metric | Value |
|---|---|
| AUC | 0.9708 |
| Accuracy | 77 % |
| False Negatives | 0 (perfect sensitivity) |
| False Positives | 141 / 234 NORMAL misclassified |

The test accuracy gap (99 % val → 77 % test) is driven by a **60 % false-positive rate on NORMAL** at t=0.3. The model catches every pneumonia case (0 FN) but over-predicts on the test NORMAL images — likely due to a distribution shift between the original train/test partitions combined with the aggressive threshold. Raising the threshold or fine-tuning on a balanced set would reduce FPs at the cost of some recall.

---

## Project Structure

```
X-ray DL/
├── X_ray_DL.ipynb      # Main notebook (all experiments)
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

> **Note:** The `chest_xray/` dataset, trained `.keras` model checkpoints, generated plots, and the `testnv/` virtual environment are excluded from version control via `.gitignore`.

---

## Setup & Usage

### Option A — Google Colab (Recommended)

1. Open `X_ray_DL.ipynb` in Google Colab
2. Upload your `kaggle.json` API token when prompted by Cell 2
3. Run all cells in order

### Option B — Local Environment

```bash
# 1. Clone the repo
git clone <repo-url>
cd "X-ray DL"

# 2. Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Place your kaggle.json in ~/.kaggle/ and chmod 600
# 4. Open the notebook in Jupyter
jupyter notebook X_ray_DL.ipynb
```

> Get your Kaggle API token from **kaggle.com → Account → API → Create New Token**.

---

## Key Techniques

- **Class weighting** — inverse-frequency weights to handle the 3:1 imbalance
- **EarlyStopping** on validation AUC with `restore_best_weights=True`
- **ModelCheckpoint** saves the best epoch per model
- **Threshold tuning** — evaluating t = 0.3 / 0.4 / 0.5 to explore the FN/FP trade-off
- **BatchNorm freezing** during fine-tuning to prevent feature drift
- **Grayscale → RGB conversion** so single-channel X-rays are compatible with ImageNet-pretrained weights

---

## Dependencies

| Package | Purpose |
|---|---|
| TensorFlow >= 2.12 | Model training & inference |
| scikit-learn | Metrics, class weights, train/val split |
| NumPy | Array operations |
| Pillow | Image loading for visualisation |
| Matplotlib / Seaborn | Plots |
| Pandas | Experiment summary table |
| kagglehub | Dataset download |

---

## License

This project is released under the [MIT License](LICENSE).
The dataset is provided by Paul Mooney under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
