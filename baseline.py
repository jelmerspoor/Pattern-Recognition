"""
The baseline: linear spectrogram + shallow CNN, with its settings given explicitly to main().

    python baseline.py

Extra command line arguments are appended and win over the baseline settings, so machine
specific things can still be changed, e.g. `python baseline.py --num-workers 4 --out results/run2`.
(Changing --feature or the model makes it a different experiment: use main.py for that.)
"""

import sys

from main import main

BASELINE_ARGS = [
    "--feature", "spec",
    "--model_name", "CNN2D_Baseline",
    "--epochs", "40",
    "--batch-size", "32",
    "--lr", "0.001",
    "--seed", "0",
    "--class-weights",
    "--out", "results/baseline",

    "--data-dir", "data_subset",
    "--meta-dir", "FSDKaggle/meta",
]

if __name__ == "__main__":
    main(BASELINE_ARGS + sys.argv[1:])
