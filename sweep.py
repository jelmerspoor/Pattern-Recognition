"""
Runs the baseline (linear spectrogram), the log-mel experiment for several mel-band counts, and
the delta, pooling and clip length variants of log-mel 64, and pretrained ResNet18 and PANN,
over several seeds. Then prints the mean and std of
the validation and test metrics per setting (compare settings on validation).

    python sweep.py --seeds 0 1 2 --n-mels 64 128 --epochs 40

Every run is a normal baseline.py / logmel.py run, only --seed, --out and the setting change.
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
    # Variants of log-mel 64, each changing one thing
    logmel64 = logmel.LOGMEL_ARGS + ["--n-mels", "64"]
    settings["logmel64_delta"] = logmel64 + ["--delta"]
    settings["logmel64_combined"] = logmel64 + ["--pooling", "combined"]
    settings["logmel64_max"] = logmel64 + ["--pooling", "max"]
    settings["logmel64_tile"] = logmel64 + ["--length-mode", "tile"]
    # Pretrained models with the best settings of our own CNN (log-mel 64, tile, average pooling)
    best = settings["logmel64_tile"]
    settings["resnet18_tile"] = best + ["--model_name", "ResNet18"]
    # PANN needs its own input (32 kHz raw audio) and a smaller learning rate for its backbone
    settings["pann_tile"] = best + ["--model_name", "PANN", "--feature", "waveform",
                                    "--sample-rate", "32000", "--backbone-lr", "0.0001"]

    summary = {}
    for name, base_args in settings.items():
        summary[name] = [run(name, base_args, s, args.out, extra) for s in args.seeds]

    for split in ("val", "test"):
        print(f"\n{split:<20}" + "".join(f"{m:>22}" for m in METRICS))
        for name, runs in summary.items():
            values = {m: [r[split][m] for r in runs] for m in METRICS}
            cells = [f"{np.mean(v):.4f} +- {np.std(v):.4f}" for v in values.values()]
            print(f"{name:<20}" + "".join(f"{c:>22}" for c in cells))
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2))
