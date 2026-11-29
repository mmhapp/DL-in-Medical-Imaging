"""Chest X-ray pneumonia classifier on PneumoniaMNIST (28x28 images).

Trains a small CNN for a few epochs, evaluates it on the test split and
produces diagnostic plots (confusion matrix, ROC curve, threshold trade-off,
example predictions and Grad-CAM heatmaps).

Install:  pip install torch torchvision medmnist scikit-learn matplotlib
Run:      python xray_pneumonia_classifier.py
"""

import matplotlib.pyplot as plt
import medmnist
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from medmnist import INFO
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_FLAG = "pneumoniamnist"
CLASS_NAMES = ["Normal", "Pneumonia"]  # label 0 / label 1
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
THRESHOLD = 0.5  # decision threshold for "pneumonia"
SEED = 0


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data():
    """Download PneumoniaMNIST and return train / val / test loaders."""
    dataset_class = getattr(medmnist, INFO[DATA_FLAG]["python_class"])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),  # scale to [-1, 1]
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
            x, y = x.to(device), y.float().to(device)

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


def plot_threshold_tradeoff(y_true, y_probs):
    thresholds = np.linspace(0.05, 0.95, 19)
    recalls = [recall_score(y_true, y_probs >= t) for t in thresholds]
    precisions = [
        precision_score(y_true, y_probs >= t, zero_division=0) for t in thresholds
    ]

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, recalls, label="Recall")  # type: ignore
    plt.plot(thresholds, precisions, label="Precision") # type: ignore
    plt.axvline(THRESHOLD, color="gray", linestyle="--", alpha=0.5)
    plt.xlabel("Threshold")
    plt.title("Effect of the decision threshold")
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
    cam = F.relu((weights * stored["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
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

    # Evaluate on the test split
    y_true, y_probs, images = predict(model, test_loader, device)
    y_pred = (y_probs >= THRESHOLD).astype(int)
    print(f"Test accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Test ROC-AUC:  {roc_auc_score(y_true, y_probs):.4f}")
    print(f"Test recall:   {recall_score(y_true, y_pred):.4f}")
    print(f"Test precision:{precision_score(y_true, y_pred, zero_division=0):.4f}")

    # Visualize results
    plot_confusion_and_roc(y_true, y_probs, y_pred)
    plot_threshold_tradeoff(y_true, y_probs)

    random_idx = rng.choice(len(y_true), 10, replace=False)
    show_samples(images, y_true, y_probs, y_pred, random_idx, "Random test images")

    wrong = np.where(y_pred != y_true)[0]
    if len(wrong) > 0:
        wrong_idx = rng.choice(wrong, min(10, len(wrong)), replace=False)
        show_samples(images, y_true, y_probs, y_pred, wrong_idx, "Misclassified images")

    plot_grad_cam(model, images, y_true, y_pred, device)


if __name__ == "__main__":
    main()