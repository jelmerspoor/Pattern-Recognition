"""
Compares finished runs side by side (metrics.json and confusion matrices from main.py):

    python compare.py results/baseline results/logmel
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

METRICS = ("map3", "accuracy", "macro_f1", "loss")


def main(run_dirs):
    runs = {d: json.loads((Path(d) / "metrics.json").read_text()) for d in run_dirs}

    print(f"{'run':<28}{'split':<6}{'epoch':>6}" + "".join(f"{m:>10}" for m in METRICS))
    for d, m in runs.items():
        for split in ("val", "test"):
            print(f"{d:<28}{split:<6}{m['best_epoch']:>6}" + "".join(f"{m[split][k]:>10.4f}" for k in METRICS))

    # Confusion matrices next to each other
    fig, axes = plt.subplots(1, len(runs), figsize=(10 * len(runs), 9), squeeze=False)
    for ax, d in zip(axes[0], runs):
        ax.imshow(mpimg.imread(Path(d) / "confusion_matrix.png"))
        ax.set_title(d)
        ax.axis("off")
    fig.tight_layout()
    out = Path("results") / "comparison_confusion_matrices.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
