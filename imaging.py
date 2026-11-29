import medmnist
from medmnist import INFO
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# 1. Lataa selkeä ja kevyt aineisto (28x28 röntgenkuvat)
data_flag = "pneumoniamnist"
info = INFO[data_flag]
DataClass = getattr(medmnist, info["python_class"])

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

train_dataset = DataClass(split="train", transform=transform, download=True)
test_dataset = DataClass(split="test", transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)


# 2. Kevyt CNN-malli
class SimpleXrayCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 1),  # binääriluokittelu (logit)
        )

    def forward(self, x):
        return self.net(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleXrayCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 3. Koulutus (muutama epookki riittää ensitestaukseen)
epochs = 5
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for x, y in train_loader:
        x = x.to(device)
        y = y.float().to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epookki {epoch + 1}/{epochs} - loss: {total_loss / len(train_loader):.4f}")

# 4. Arviointi testidatalla
model.eval()
y_true, y_probs = [], []
with torch.no_grad():
    for x, y in test_loader:
        probs = torch.sigmoid(model(x.to(device))).cpu().numpy().ravel()
        y_probs.extend(probs)
        y_true.extend(y.numpy().ravel())

y_true = np.array(y_true)
y_probs = np.array(y_probs)
y_pred = (y_probs >= 0.5).astype(int)

print(f"Test Accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"Test ROC-AUC:  {roc_auc_score(y_true, y_probs):.4f}")