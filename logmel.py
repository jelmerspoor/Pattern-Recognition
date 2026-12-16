"""
The log-mel experiment: identical to the baseline except for the input feature.

    python logmel.py

It is built from BASELINE_ARGS, so only the settings below differ from baseline.py. Extra command
line arguments are appended and win, e.g. `python logmel.py --n-mels 128 --out results/logmel128`.
"""

import sys

from baseline import BASELINE_ARGS
from main import main

LOGMEL_ARGS = BASELINE_ARGS + [
    "--feature", "logmel",
    "--n-mels", "64",
    "--out", "results/logmel",
]

if __name__ == "__main__":
    main(LOGMEL_ARGS + sys.argv[1:])
