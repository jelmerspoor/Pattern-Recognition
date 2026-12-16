"""
Runs the baseline (linear spectrogram) and the log-mel experiment for several mel-band counts
and seeds, then prints the mean and std of the test metrics per setting.

    python sweep.py --seeds 0 1 2 --n-mels 64 128 --epochs 40

Every run is a normal baseline.py / logmel.py run, only --seed, --n-mels and --out change.
Runs that already have a metrics.json are skipped, so an interrupted sweep can be restarted.
Extra arguments after `--` are passed on to every run, e.g. `-- --num-workers 4`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import baseline
import logmel
from main import main

METRICS = ("map3", "accuracy", "macro_f1")


def run(name, base_args, seed, out_root, extra):
    out = Path(out_root) / f"{name}_seed{seed}"
    if not (out / "metrics.json").exists():
        main(base_args + ["--seed", str(seed), "--out", str(out)] + extra)
    return json.loads((out / "metrics.json").read_text())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-mels", type=int, nargs="+", default=[64, 128])
    p.add_argument("--out", default="results/sweep")
    args, extra = p.parse_known_args()
    return args, [a for a in extra if a != "--"]


if __name__ == "__main__":
    args, extra = parse_args()

    settings = {"spec": baseline.BASELINE_ARGS}
    for n in args.n_mels:
        settings[f"logmel{n}"] = logmel.LOGMEL_ARGS + ["--n-mels", str(n)]

    summary = {}
    for name, base_args in settings.items():
        summary[name] = [run(name, base_args, s, args.out, extra)["test"] for s in args.seeds]

    print(f"\n{'setting':<12}" + "".join(f"{m:>22}" for m in METRICS))
    for name, runs in summary.items():
        cells = [f"{np.mean([r[m] for r in runs]):.4f} +- {np.std([r[m] for r in runs]):.4f}" for m in METRICS]
        print(f"{name:<12}" + "".join(f"{c:>22}" for c in cells))
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2))
