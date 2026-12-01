import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path
import matplotlib.pyplot as plt
import medmnist
import numpy as np
import pyspark.sql.functions as F
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from medmnist import INFO
from pyspark.sql import SparkSession
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_FLAG = "pneumoniamnist"
PARQUET_DIR = Path("data")
CLASS_NAMES = ["Normal", "Pneumonia"]
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
THRESHOLD = 0.5
SEED = 0


# ----------------------------------------------------------------------------
# Dataset from Spark Parquet output
# ----------------------------------------------------------------------------
class ParquetXrayDataset(Dataset):
    """PyTorch Dataset backed by Spark-processed Parquet files."""

    def __init__(self, parquet_path: Path):
        # Luetaan pyarrow/pandasilla tai suoraan Sparkista; tässä kevyt luku DataLoaderille
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path, columns=["pixels", "label"])
        pixels_col = table["pixels"].to_pylist()
        labels_col = table["label"].to_numpy(zero_copy_only=False)

        # Normalisoidaan [0, 255] -> [0, 1] -> [-1, 1] kuten alkuperäisessä transformissa
        arr = np.asarray(pixels_col, dtype=np.float32).reshape(-1, 1, 28, 28)
        if arr.max() > 1.5:
            arr = arr / 255.0
        self.images = (arr - 0.5) / 0.5
        self.labels = labels_col.astype(np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), torch.tensor(self.labels[idx], dtype=torch.long)


def load_data():
    """Load train / val / test loaders from Spark Parquet (or fallback to MedMNIST)."""
    if (PARQUET_DIR / "train").exists():
        train_set = ParquetXrayDataset(PARQUET_DIR / "train")
        val_set = ParquetXrayDataset(PARQUET_DIR / "val")
        test_set = ParquetXrayDataset(PARQUET_DIR / "test")
    else:
        import torchvision.transforms as transforms

        dataset_class = getattr(medmnist, INFO[DATA_FLAG]["python_class"])
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        train_set = dataset_class(split="train", transform=transform, download=True)
        val_set = dataset_class(split="val", transform=transform, download=True)
        test_set = dataset_class(split="test", transform=transform, download=True)

    return (
        DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(val_set, batch_size=128, shuffle=False),
        DataLoader(test_set, batch_size=128, shuffle=False),
    )


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class SimpleXrayCNN(nn.Module):
    """Two conv blocks followed by a single linear layer (outputs one logit)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # 0
            nn.ReLU(),                                    # 1
            nn.MaxPool2d(2),                              # 2  (28 -> 14)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 3
            nn.ReLU(),                                    # 4  <- Grad-CAM layer
            nn.MaxPool2d(2),                              # 5  (14 -> 7)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ----------------------------------------------------------------------------
# Training and inference
# ----------------------------------------------------------------------------
def predict(model, loader, device):
    """Return (true labels, pneumonia probabilities, images) for a data loader."""
    model.eval()
    y_true, y_probs, images = [], [], []
    with torch.no_grad():
        for x, y in loader:
            probs = torch.sigmoid(model(x.to(device))).cpu().numpy().ravel()
            y_probs.append(probs)
            y_true.append(y.numpy().ravel())
            images.append(x.numpy())
    return np.concatenate(y_true), np.concatenate(y_probs), np.concatenate(images)


def train(model, train_loader, val_loader, device):
    """Train the model and print train loss and validation AUC for every epoch."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_true, val_probs, _ = predict(model, val_loader, device)
        print(
            f"Epoch {epoch}/{EPOCHS} - "
            f"train loss: {total_loss / len(train_loader):.4f} - "
            f"val AUC: {roc_auc_score(val_true, val_probs):.4f}"
        )


# ----------------------------------------------------------------------------
# Spark threshold evaluation
# ----------------------------------------------------------------------------
def evaluate_thresholds_with_spark(y_true, y_probs, thresholds):
    """Compute TP, FP, FN, TN, recall, and precision across thresholds in Spark."""
    spark = (
        SparkSession.builder
        .appName("PneumoniaMNIST-Threshold-Eval")
        .master("local[*]")
        .getOrCreate()
    )

    preds_rows = [(int(t), float(p)) for t, p in zip(y_true, y_probs)]
    preds_df = spark.createDataFrame(preds_rows, ["y_true", "y_prob"])

    thresh_rows = [(float(th),) for th in thresholds]
    thresh_df = spark.createDataFrame(thresh_rows, ["threshold"])

    # Cross join pientä kynnysarvotaulukkoa varten; suurissa aineistoissa broadcast on tehokas
    joined = preds_df.crossJoin(F.broadcast(thresh_df)).withColumn(
        "y_pred", F.when(F.col("y_prob") >= F.col("threshold"), 1).otherwise(0)
    )

    metrics_df = (
        joined.groupBy("threshold")
        .agg(
            F.sum(F.when((F.col("y_true") == 1) & (F.col("y_pred") == 1), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("y_true") == 0) & (F.col("y_pred") == 1), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("y_true") == 1) & (F.col("y_pred") == 0), 1).otherwise(0)).alias("fn"),
            F.sum(F.when((F.col("y_true") == 0) & (F.col("y_pred") == 0), 1).otherwise(0)).alias("tn"),
        )
        .withColumn(
            "recall",
            F.when((F.col("tp") + F.col("fn")) > 0, F.col("tp") / (F.col("tp") + F.col("fn"))).otherwise(0.0),
        )
        .withColumn(
            "precision",
            F.when((F.col("tp") + F.col("fp")) > 0, F.col("tp") / (F.col("tp") + F.col("fp"))).otherwise(0.0),
        )
        .orderBy("threshold")
    )

    pdf = metrics_df.toPandas()
    spark.stop()
    return pdf


# ----------------------------------------------------------------------------
# Visualizations
# ----------------------------------------------------------------------------
def plot_confusion_and_roc(y_true, y_probs, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred), display_labels=CLASS_NAMES
    ).plot(ax=axes[0], colorbar=False)
    axes[0].set_title(f"Confusion matrix (threshold {THRESHOLD})")

    fpr, tpr, _ = roc_curve(y_true, y_probs)
    axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_probs):.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate (recall)")
    axes[1].set_title("ROC curve")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def plot_threshold_tradeoff_from_df(df_metrics):
    plt.figure(figsize=(6, 4))
    plt.plot(df_metrics["threshold"], df_metrics["recall"], label="Recall")
    plt.plot(df_metrics["threshold"], df_metrics["precision"], label="Precision")
    plt.axvline(THRESHOLD, color="gray", linestyle="--", alpha=0.5)
    plt.xlabel("Threshold")
    plt.title("Effect of the decision threshold (Spark)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def show_samples(images, y_true, y_probs, y_pred, indices, title):
    """Plot images with predictions (green = correct, red = wrong)."""
    n_cols = (len(indices) + 1) // 2
    fig, axes = plt.subplots(2, n_cols, figsize=(2 * n_cols, 4.5), squeeze=False)

    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), indices):
        ax.imshow(images[i, 0], cmap="gray")
        correct = y_pred[i] == y_true[i]
        ax.set_title(
            f"true={y_true[i]}  p={y_probs[i]:.2f}",
            fontsize=8,
            color="green" if correct else "red",
        )

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def grad_cam(model, image, device):
    """Return a [0, 1] heatmap showing which regions drive the pneumonia logit."""
    model.eval()
    stored = {}
    handle = model.features[4].register_forward_hook(
        lambda module, inputs, output: stored.update(act=output)
    )
    logit = model(image.unsqueeze(0).to(device))
    handle.remove()

    grads = torch.autograd.grad(logit.sum(), stored["act"])[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F_nn.relu((weights * stored["act"]).sum(dim=1, keepdim=True))
    cam = F_nn.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def plot_grad_cam(model, images, y_true, y_pred, device, n=6):
    hits = np.where((y_true == 1) & (y_pred == 1))[0][:n]
    if len(hits) == 0:
        print("No true positives available for Grad-CAM.")
        return

    fig, axes = plt.subplots(2, len(hits), figsize=(2 * len(hits), 4.5), squeeze=False)
    for col, i in enumerate(hits):
        cam = grad_cam(model, torch.tensor(images[i]), device)
        axes[0, col].imshow(images[i, 0], cmap="gray")
        axes[1, col].imshow(images[i, 0], cmap="gray")
        axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    axes[0, 0].set_title("Original", fontsize=9)
    axes[1, 0].set_title("Grad-CAM", fontsize=9)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = load_data()
    model = SimpleXrayCNN().to(device)

    train(model, train_loader, val_loader, device)

    y_true, y_probs, images = predict(model, test_loader, device)
    y_pred = (y_probs >= THRESHOLD).astype(int)
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Test ROC-AUC:  {roc_auc_score(y_true, y_probs):.4f}")
    print(f"Test recall:   {recall_score(y_true, y_pred):.4f}")
    print(f"Test precision:{precision_score(y_true, y_pred, zero_division=0):.4f}")

    thresholds = np.linspace(0.05, 0.95, 19)
    df_metrics = evaluate_thresholds_with_spark(y_true, y_probs, thresholds)
    print(df_metrics.to_string(index=False))

    plot_confusion_and_roc(y_true, y_probs, y_pred)
    plot_threshold_tradeoff_from_df(df_metrics)

    random_idx = rng.choice(len(y_true), 10, replace=False)
    show_samples(images, y_true, y_probs, y_pred, random_idx, "Random test images")

    wrong = np.where(y_pred != y_true)[0]
    if len(wrong) > 0:
        wrong_idx = rng.choice(wrong, min(10, len(wrong)), replace=False)
        show_samples(images, y_true, y_probs, y_pred, wrong_idx, "Misclassified images")

    plot_grad_cam(model, images, y_true, y_pred, device)


if __name__ == "__main__":
    main()