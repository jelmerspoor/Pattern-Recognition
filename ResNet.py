from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from datahandler import get_datasets

class GlobalCombinedPooling(nn.Module):
    def __init__(self):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        avg = self.avg_pool(x)
        max_values = self.max_pool(x)

        return avg + max_values
    
# Variables
num_classes = 41
batch_size = 32
learning_rate = 0.001
num_epochs = 40
torch.manual_seed(0)

# The device, model, criterion and optimizer we are using
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained ResNet18
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Adapt the input layer to single-channel spectrograms
old_conv = model.conv1

model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

# Reuse pretrained convolution weights
with torch.no_grad():
    model.conv1.weight.copy_(
        old_conv.weight.mean(dim=1, keepdim=True)
    )

# Combine global average and global max pooling
model.avgpool = GlobalCombinedPooling()

# Adapt the output layer to 41 classes
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Move the model to the GPU
model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

# The datasets (train / validation split of the train set, plus the untouched test set)
train_dataset, val_dataset, test_dataset, classes = get_datasets("FSDKaggle")

# Class-weighted cross-entropy: rarer classes get a larger weight
class_counts = np.bincount(train_dataset.labels, minlength=num_classes)
criterion.weight = torch.tensor(
    len(train_dataset) / (num_classes * class_counts), dtype=torch.float32, device=device
)

# The dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

train_losses = []
val_losses = []
val_map3_scores = []
best_map3 = float("-inf")

# Training and validation functions
for epoch in range(num_epochs):

    # Training phase
    model.train()
    running_loss = 0.0

    for spectrograms, labels in train_loader:
        spectrograms = spectrograms.to(device)
        labels = labels.to(device)

        # clear the previously used gradiant
        optimizer.zero_grad()

        # Forward pass
        logits = model(spectrograms)

        # Calculate loss
        loss = criterion(logits, labels)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

    train_loss = running_loss / len(train_loader.dataset)

    # Weights for calculating MAP@3
    ranks = torch.tensor([1.0, 0.5, 1.0 / 3.0], device=device)

    # Validation phase
    model.eval()
    running_val_loss = 0.0
    correct = 0
    map3_sum = 0.0
    val_true = []
    val_pred = []

    # Disable gradient calculations during validation
    with torch.no_grad():
        for spectrograms, labels in val_loader:
            spectrograms = spectrograms.to(device)
            labels = labels.to(device)

            # Forward pass
            logits = model(spectrograms)

            # Calculate validation loss
            loss = criterion(logits, labels)

            running_val_loss += loss.item() * labels.size(0)

            # Calculate accuracy
            predictions = logits.argmax(dim=1)
            val_true.extend(labels.tolist())
            val_pred.extend(predictions.tolist())

            correct += (predictions == labels).sum().item()

            # Get the three highest scoring predictions
            top3 = logits.topk(3, dim=1).indices

            # Calculate MAP@3
            matches = top3 == labels.unsqueeze(1)
            map3_sum += (matches * ranks).sum().item()

    # Calculate the average validation metrics
    val_loss = running_val_loss / len(val_loader.dataset)
    val_accuracy = correct / len(val_loader.dataset)
    map3 = map3_sum / len(val_loader.dataset)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_map3_scores.append(map3)

    if map3 > best_map3:
        best_map3 = map3
        best_epoch = epoch + 1
        best_val_true = val_true
        best_val_pred = val_pred
        # Keep the weights of the best epoch, not the last one
        torch.save(model.state_dict(), "resnet18.pth")

    # Print the results of the current epoch
    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val accuracy: {val_accuracy:.4f} | "
        f"MAP@3: {map3:.4f}"
    )

epochs = range(1, num_epochs + 1)
results_dir = Path("results/resnet18")
results_dir.mkdir(parents=True, exist_ok=True)

# Final evaluation of the best epoch on the validation and test set
model.load_state_dict(torch.load("resnet18.pth", weights_only=True))
model.eval()
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

for split, loader in (("val", val_loader), ("test", test_loader)):
    with torch.no_grad():
        outputs = [(model(x.to(device)).cpu(), y) for x, y in loader]
    logits = torch.cat([o for o, _ in outputs])
    labels = torch.cat([y for _, y in outputs])
    top3 = logits.topk(3, dim=1).indices
    map3 = ((top3 == labels.unsqueeze(1)) * ranks.cpu()).sum(dim=1).mean().item()
    accuracy = (top3[:, 0] == labels).float().mean().item()
    macro_f1 = f1_score(labels, top3[:, 0], average="macro")
    print(f"Best epoch {best_epoch} | {split}: MAP@3 {map3:.4f} | "
          f"accuracy {accuracy:.4f} | macro F1 {macro_f1:.4f}")
    # Kept for the error analysis
    np.savez(results_dir / f"{split}_predictions.npz", logits=logits.numpy(), labels=labels.numpy())

fig, ax = plt.subplots()
ax.plot(epochs, train_losses, marker="o", label="Training")
ax.plot(epochs, val_losses, marker="o", label="Validation")
ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
ax.set_xticks(range(0, num_epochs + 1, 5))
ax.legend()
fig.tight_layout()
fig.savefig(results_dir / "loss_per_epoch.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots()
ax.plot(epochs, val_map3_scores, marker="o")
ax.set(xlabel="Epoch", ylabel="MAP@3", title="Validation MAP@3")
ax.set_xticks(range(0, num_epochs + 1, 5))
fig.tight_layout()
fig.savefig(results_dir / "map3_per_epoch.png", dpi=200)
plt.close(fig)

# Confusion matrix for the epoch with the highest validation MAP@3.
fig, ax = plt.subplots(figsize=(14, 12))

ConfusionMatrixDisplay.from_predictions(
    best_val_true,
    best_val_pred,
    labels=list(range(num_classes)),
    display_labels=classes,
    xticks_rotation=90,
    include_values=False,
    cmap="Blues",
    ax=ax,
)

ax.set_title(f"Validation confusion matrix (epoch {best_epoch}, MAP@3 {best_map3:.4f})")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("True Class")
fig.tight_layout()
fig.savefig(results_dir / "confusion_matrix.png", dpi=200)
plt.close(fig)
