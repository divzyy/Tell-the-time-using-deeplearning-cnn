# Tell the Time with CNNs

Predicting the time shown on an analog clock image with convolutional neural networks (TensorFlow/Keras).

The project compares several ways of framing the problem: classification, plain regression, a multi-head model and a cyclical (sine/cosine) encoding of the time. The best model, a deeper CNN trained on the sine/cosine targets, reaches a **common-sense error of 8.5 minutes** on the test set.

It also includes a warm-up study (Task 1) that tunes MLP/CNN hyperparameters on Fashion-MNIST and then transfers the best settings to CIFAR-10.

## Results

| Model | Metric | Result |
|---|---|---|
| Classification, 12 classes | Accuracy | 47% |
| Classification, 720 classes | Common-sense error | 182.9 min |
| Regression (single output) | Common-sense error | 114.2 min |
| Multi-head (hour + minute) | Common-sense error | 93 min |
| Sine/cosine encoding | Common-sense error | 24.4 min |
| **Optimised sine/cosine CNN** | **Common-sense error** | **8.52 min** |

The common-sense error is the circular distance between the true and predicted time on a 12-hour clock, so 11:55 vs 00:05 counts as 10 minutes, not 11 hours 50 minutes.

Task 1: the best Fashion-MNIST configuration reached 92.7% test accuracy, and the best configuration transferred to CIFAR-10 reached 73.7%.

Training curves and plots for each model are in [`figures/`](figures), and the Task 1 summaries are in [`results/`](results).

## Architecture

### Pipeline

```
images.npy, labels.npy
        |
        v
Preprocessing: scale pixels to [0, 1], add channel axis,
encode labels (class index / fractional hour / hour+minute / sin,cos)
        |
        v
Split 80 / 10 / 10 (train / validation / test, random_state=42)
        |
        v
CNN backbone (shared design across tasks)
        |
        v
Task-specific output head
        |
        v
Evaluation: accuracy or MAE + common-sense error in minutes
```

### Label encodings and output heads

| Approach | Target | Output layer | Loss |
|---|---|---|---|
| Classification | Time binned into 12, 24 or 720 classes | `Dense(n, softmax)` | Sparse categorical cross-entropy |
| Regression | Fractional hour, e.g. 3:30 → 3.5 | `Dense(1, linear)` | MSE |
| Multi-head | Hour and minute as two separate targets | `Dense(1)` for hour + `Dense(1)` for minute | Circular MSE (hour, weight 2) + MSE (minute) |
| Sine/cosine | Angle θ = 2π · (hour + minute/60) / 12, target (sin θ, cos θ) | `Dense(2, linear)` | MSE |

Classification and plain regression both break at the 12 → 1 wrap-around. Mapping the time onto a circle with sin/cos removes that discontinuity, which is where the big jump in accuracy comes from. The predicted time is recovered with `atan2(sin, cos)`.

### Final model (`task_2_2.py`)

```
Input (150 x 150 x 1)
 -> RandomRotation(0.08) -> RandomTranslation(0.1) -> RandomZoom(0.15)   [training only]
 -> Conv2D 32, 5x5, ReLU  -> MaxPool 2x2 -> BatchNorm
 -> Conv2D 64, 3x3, ReLU  -> MaxPool 2x2 -> BatchNorm
 -> Conv2D 128, 3x3, ReLU -> MaxPool 2x2 -> BatchNorm
 -> Conv2D 256, 3x3, ReLU -> MaxPool 2x2 -> BatchNorm
 -> Conv2D 512, 3x3, ReLU -> MaxPool 2x2 -> BatchNorm
 -> Flatten -> Dense 512, ReLU, L2(1e-4) -> Dropout 0.5
 -> Dense 2, linear  (sin θ, cos θ)
```

Training: Adam (lr 5e-5), batch size 64, up to 250 epochs, EarlyStopping (patience 20, best weights restored) and ReduceLROnPlateau (factor 0.5, patience 8).

## Repository structure

```
.
├── task_1.py / task_1.ipynb                  Task 1: hyperparameter search on Fashion-MNIST, transfer to CIFAR-10
├── classification_2_1a.py / class_task_2_1a.ipynb   Classification (12 / 24 / 720 classes)
├── reg_task_2_1b.py / reg_task_2_1b.ipynb    Single-output regression
├── reg_task_2c.py / multi_head_2_1c.ipynb    Multi-head model (hour + minute)
├── reg_task_2_1d.py / sin_cos_2d.ipynb       Sine/cosine encoding
├── task_2_2.py / task_2_2.ipynb              Optimised sine/cosine CNN (final model)
├── figures/                                  Training curves and prediction plots
├── results/                                  Task 1 summaries (CSV, JSON, plots)
└── requirements.txt
```

## Data

The clock dataset is **not included** in this repository.

- `images.npy`: grayscale analog clock images, 150 x 150 pixels, shape `(N, 150, 150)`
- `labels.npy`: the matching times, shape `(N, 2)` as `[hour, minute]`

The dataset was provided with the course assignment. Place both files in the repository root before running the Task 2 scripts or notebooks.

Task 1 uses Fashion-MNIST and CIFAR-10, which Keras downloads automatically (`tf.keras.datasets`).

## How to run

```bash
git clone https://github.com/<your-username>/tell-the-time-cnn.git
cd tell-the-time-cnn
pip install -r requirements.txt

# put images.npy and labels.npy here, then for example:
python classification_2_1a.py
python reg_task_2_1d.py
python task_2_2.py
```

The notebooks contain the same code split into cells and run fine in Google Colab (a T4 GPU is enough). Trained models (`.h5`) are saved locally and are not tracked in git.

## Tech stack

Python, TensorFlow/Keras, NumPy, pandas, scikit-learn, Matplotlib
