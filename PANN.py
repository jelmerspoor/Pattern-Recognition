from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from panns_inference.models import Cnn14
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

# PANN generates its own log-mel spectrogram
from datahandler import get_datasets


# Pretrained Audio Neural Network
class PANN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # Pretrained CNN14 architecture
        self.backbone = Cnn14(
            sample_rate=32000,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50,
            fmax=14000,
            classes_num=527
        )

        # Automatically download pretrained AudioSet weights
        checkpoint = torch.hub.load_state_dict_from_url(
            "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",
            map_location="cpu",
            progress=True,
            file_name="Cnn14_mAP=0.431.pth",
            weights_only=True
        )

        self.backbone.load_state_dict(
            checkpoint["model"]
        )

        # Remove the original classification head
        self.backbone.fc_audioset = nn.Identity()

        # New classification head
        self.classifier = nn.Linear(
            2048, num_classes
        )

    # How the data is passed through the model
    def forward(self, x):

        # PANN expects raw audio: (batch_size, audio_samples)
        if x.ndim != 2:
            raise ValueError(
                f"Expected raw waveforms with shape (B, N), "
                f"but received {x.shape}"
            )

        output = self.backbone(x)
        embedding = output["embedding"]
        logits = self.classifier(embedding)

        return logits


# Variables
num_classes = 41
batch_size = 8
learning_rate_backbone = 0.0001
learning_rate_classifier = 0.001
num_epochs = 40

torch.manual_seed(0)
np.random.seed(0)

# Directory for storing the results
results_dir = Path("results/pann_finetuned")
results_dir.mkdir(parents=True, exist_ok=True)

checkpoint_path = results_dir / "pann_finetuned.pth"

# The device, model, criterion and optimizer we are using
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = PANN(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    [
        {
            "params": model.backbone.parameters(),
            "lr": learning_rate_backbone
        },
        {
            "params": model.classifier.parameters(),
            "lr": learning_rate_classifier
        }
    ]
)

# Print model information
num_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"Device: {device}")
print(f"Trainable parameters: {num_parameters:,}")

# The datasets
# Train / validation split of the train set,
# plus the untouched test set
train_dataset, val_dataset, test_dataset, classes = get_datasets(
    "FSDKaggle",
    sample_rate=32000,
    crop_sec=5,
    return_waveform=True
)

assert len(classes) == num_classes, (
    f"Expected {num_classes} classes, "
    f"but found {len(classes)}"
)

# Class-weighted cross-entropy:
# rarer classes get a larger weight
class_counts = np.bincount(
    train_dataset.labels,
    minlength=num_classes
)

class_weights = np.zeros(
    num_classes,
    dtype=np.float32
)

# Avoid division by zero for missing classes
present_classes = class_counts > 0

class_weights[present_classes] = (
    len(train_dataset) /
    (num_classes * class_counts[present_classes])
)

criterion.weight = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

if not present_classes.all():
    raise ValueError(
        "Not all classes are represented in the training set."
    )

# The dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    pin_memory=device.type == "cuda"
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    pin_memory=device.type == "cuda"
)

# Check the input and output dimensions before training
waveforms, labels = next(iter(train_loader))

print(f"Input shape: {waveforms.shape}")
print(f"Labels shape: {labels.shape}")

model.eval()

with torch.no_grad():
    logits = model(
        waveforms.to(device, dtype=torch.float32)
    )

print(f"Output shape: {logits.shape}")

assert logits.shape == (
    waveforms.shape[0],
    num_classes
)

# Store the training and validation results
train_losses = []
val_losses = []
val_map3_scores = []

best_map3 = float("-inf")
best_epoch = 0

# Weights for calculating MAP@3
ranks = torch.tensor(
    [1.0, 0.5, 1.0 / 3.0],
    device=device
)

# Training and validation functions
for epoch in range(num_epochs):

    # Training phase
    model.train()

    running_loss = 0.0
    running_weight = 0.0

    for waveforms, labels in train_loader:

        waveforms = waveforms.to(
            device,
            dtype=torch.float32,
            non_blocking=True
        )

        labels = labels.to(
            device,
            dtype=torch.long,
            non_blocking=True
        )

        # Clear the previously used gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        logits = model(waveforms)

        # Calculate loss
        loss = criterion(logits, labels)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        # Accumulate the weighted loss
        batch_weight = criterion.weight[labels].sum().item()

        running_loss += loss.item() * batch_weight
        running_weight += batch_weight

    # Calculate average training loss
    train_loss = running_loss / running_weight

    # Validation phase
    model.eval()

    running_val_loss = 0.0
    running_val_weight = 0.0

    correct = 0
    map3_sum = 0.0

    val_true = []
    val_pred = []

    # Disable gradient calculations during validation
    with torch.no_grad():

        for waveforms, labels in val_loader:

            waveforms = waveforms.to(
                device,
                dtype=torch.float32,
                non_blocking=True
            )

            labels = labels.to(
                device,
                dtype=torch.long,
                non_blocking=True
            )

            # Forward pass
            logits = model(waveforms)

            # Calculate validation loss
            loss = criterion(logits, labels)

            # Accumulate the weighted validation loss
            batch_weight = (
                criterion.weight[labels].sum().item()
            )

            running_val_loss += loss.item() * batch_weight
            running_val_weight += batch_weight

            # Calculate accuracy
            predictions = logits.argmax(dim=1)

            val_true.extend(labels.cpu().tolist())
            val_pred.extend(predictions.cpu().tolist())

            correct += (
                predictions == labels
            ).sum().item()

            # Get the three highest scoring predictions
            top3 = logits.topk(3, dim=1).indices

            # Calculate MAP@3
            matches = top3 == labels.unsqueeze(1)

            map3_sum += (
                matches * ranks
            ).sum().item()

    # Calculate the average validation metrics
    val_loss = running_val_loss / running_val_weight

    val_accuracy = correct / len(val_loader.dataset)

    map3 = map3_sum / len(val_loader.dataset)

    # Store the results
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_map3_scores.append(map3)

    # Keep the weights of the best epoch,
    # not the last one
    if map3 > best_map3:

        best_map3 = map3
        best_epoch = epoch + 1

        best_val_true = val_true
        best_val_pred = val_pred

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

    # Print the results of the current epoch
    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val accuracy: {val_accuracy:.4f} | "
        f"MAP@3: {map3:.4f} | "
        f"Best MAP@3: {best_map3:.4f}",
        flush=True
    )


epochs = range(1, num_epochs + 1)

# Final evaluation of the best epoch
# on the validation and test set
model.load_state_dict(
    torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
)

model.eval()

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    pin_memory=device.type == "cuda"
)

for split, loader in (
    ("val", val_loader),
    ("test", test_loader)
):

    all_logits = []
    all_labels = []

    with torch.no_grad():

        for waveforms, labels in loader:

            waveforms = waveforms.to(
                device,
                dtype=torch.float32,
                non_blocking=True
            )

            logits = model(waveforms)

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    # Get the three highest scoring predictions
    top3 = logits.topk(3, dim=1).indices

    # Calculate MAP@3
    map3 = (
        (top3 == labels.unsqueeze(1)) * ranks.cpu()
    ).sum(dim=1).mean().item()

    # Calculate accuracy
    accuracy = (
        top3[:, 0] == labels
    ).float().mean().item()

    # Calculate macro F1
    macro_f1 = f1_score(
        labels.numpy(),
        top3[:, 0].numpy(),
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0
    )

    print(
        f"Best epoch {best_epoch} | "
        f"{split}: "
        f"MAP@3 {map3:.4f} | "
        f"Accuracy {accuracy:.4f} | "
        f"Macro F1 {macro_f1:.4f}"
    )

    # Kept for the error analysis
    np.savez(
        results_dir / f"{split}_predictions.npz",
        logits=logits.numpy(),
        labels=labels.numpy()
    )


# Training and validation loss plot
fig, ax = plt.subplots()

ax.plot(
    epochs,
    train_losses,
    marker="o",
    label="Training"
)

ax.plot(
    epochs,
    val_losses,
    marker="o",
    label="Validation"
)

ax.set(
    xlabel="Epoch",
    ylabel="Loss",
    title="PANN training and validation loss"
)

ax.set_xticks(
    range(0, num_epochs + 1, 5)
)

ax.legend()

fig.tight_layout()

fig.savefig(
    results_dir / "loss_per_epoch.png",
    dpi=200
)

plt.close(fig)


# Validation MAP@3 plot
fig, ax = plt.subplots()

ax.plot(
    epochs,
    val_map3_scores,
    marker="o"
)

ax.set(
    xlabel="Epoch",
    ylabel="MAP@3",
    title="PANN validation MAP@3"
)

ax.set_xticks(
    range(0, num_epochs + 1, 5)
)

fig.tight_layout()

fig.savefig(
    results_dir / "map3_per_epoch.png",
    dpi=200
)

plt.close(fig)


# Confusion matrix for the epoch
# with the highest validation MAP@3
fig, ax = plt.subplots(figsize=(14, 12))

ConfusionMatrixDisplay.from_predictions(
    best_val_true,
    best_val_pred,
    labels=list(range(num_classes)),
    display_labels=classes,
    xticks_rotation=90,
    include_values=False,
    cmap="Blues",
    ax=ax
)

ax.set_title(
    f"PANN validation confusion matrix "
    f"(epoch {best_epoch}, MAP@3 {best_map3:.4f})"
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("True Class")

fig.tight_layout()

fig.savefig(
    results_dir / "confusion_matrix.png",
    dpi=200
)

plt.close(fig)