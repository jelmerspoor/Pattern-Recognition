"""
Training and evaluation functions: one training epoch, evaluation with the metrics from the
report (MAP@3, accuracy, macro F1), and the fit loop that keeps the best epoch.
"""

import numpy as np
import torch
from sklearn.metrics import f1_score

# Weights for calculating MAP@3 (one true label per clip: 1, 1/2, 1/3 for rank 1, 2, 3)
RANKS = torch.tensor([1.0, 0.5, 1.0 / 3.0])


def class_weights(labels, num_classes):
    """Class-weighted cross-entropy: rarer classes get a larger weight."""
    counts = np.bincount(labels, minlength=num_classes)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


def compute_metrics(logits, labels):
    """MAP@3, accuracy and macro F1 from the logits [n, classes] and labels [n] (cpu tensors)."""
    top3 = logits.topk(3, dim=1).indices
    return {
        "map3": ((top3 == labels.unsqueeze(1)) * RANKS).sum(dim=1).mean().item(),
        "accuracy": (top3[:, 0] == labels).float().mean().item(),
        "macro_f1": f1_score(labels, top3[:, 0], average="macro"),
    }


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for spectrograms, labels in loader:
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

    return running_loss / len(loader.dataset)


def average_by_clip(logits, labels, window_to_clip):
    """
    Averages the predictions of overlapping windows of the same clip (tile mode) and returns
    the averaged logits and the labels (one per clip).
    """
    n_clips = int(window_to_clip.max()) + 1
    counts = torch.bincount(window_to_clip, minlength=n_clips).unsqueeze(1)
    summed = torch.zeros(n_clips, logits.size(1)).index_add_(0, window_to_clip, logits)
    clip_labels = torch.zeros(n_clips, dtype=labels.dtype)
    clip_labels[window_to_clip] = labels  # All windows of the same clip have the same label
    return summed / counts, clip_labels


@torch.no_grad()  # Disable gradient calculations during evaluation
def evaluate(model, loader, criterion, device):
    """Returns the loss, the metrics, and the logits and labels (for the error analysis)."""
    model.eval()
    running_loss = 0.0
    all_logits, all_labels = [], []

    for spectrograms, labels in loader:
        logits = model(spectrograms.to(device))
        running_loss += criterion(logits, labels.to(device)).item() * labels.size(0)
        all_logits.append(logits.cpu())
        all_labels.append(labels)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    loss = running_loss / len(loader.dataset)

    # Datasets that cut a clip into windows (tile mode) need to average the predictions of the windows of the same clip.
    window_to_clip = getattr(loader.dataset, "window_to_clip", None)
    if window_to_clip is not None:
        logits, labels = average_by_clip(logits, labels, window_to_clip)
        loss = criterion(logits.to(device), labels.to(device)).item()

    return {
        "loss": loss,
        **compute_metrics(logits, labels),
        "logits": logits,
        "labels": labels,
    }


def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs, checkpoint):
    """
    Trains for the given number of epochs and saves the weights of the epoch with the highest
    validation MAP@3 (not the last epoch) to checkpoint.
    Returns the history (per epoch losses and MAP@3) and the best epoch (1-based) with its MAP@3.
    """
    history = {"train_loss": [], "val_loss": [], "val_map3": []}
    best_map3, best_epoch = float("-inf"), 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_map3"].append(val["map3"])

        if val["map3"] > best_map3:
            best_map3, best_epoch = val["map3"], epoch
            torch.save(model.state_dict(), checkpoint)

        # Print the results of the current epoch
        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val['loss']:.4f} | "
            f"Val accuracy: {val['accuracy']:.4f} | "
            f"MAP@3: {val['map3']:.4f}"
        )

    return history, best_epoch, best_map3
