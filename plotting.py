import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_loss(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots()
    ax.plot(epochs, history["train_loss"], marker="o", label="Training")
    ax.plot(epochs, history["val_loss"], marker="o", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    ax.set_xticks(range(0, len(epochs) + 1, 5))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_map3(history, path):
    epochs = range(1, len(history["val_map3"]) + 1)
    fig, ax = plt.subplots()
    ax.plot(epochs, history["val_map3"], marker="o")
    ax.set(xlabel="Epoch", ylabel="MAP@3", title="Validation MAP@3")
    ax.set_xticks(range(0, len(epochs) + 1, 5))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, classes, title, path):
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        display_labels=classes,
        xticks_rotation=90,
        include_values=False,
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
