"""
Isolated tests against the baseline: every run changes exactly one thing compared to baseline.py
(same epochs, batch size, lr, seed, class weights, data and split). Results of all runs go into
one csv with the hyperparameters, what changed and the metrics.

    python isolation.py --num-workers 4

Finished runs (with a metrics.json) are skipped, so an interrupted session can be restarted.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from baseline import BASELINE_ARGS
from main import main

OUT_ROOT = Path("results/isolation")
CSV_PATH = Path("results/isolation_results.csv")

# name: (what changed compared to the baseline, extra arguments that override the baseline)
RUNS = {
    "baseline": ("nothing (linear spectrogram, 1 channel, zero-pad/crop to L)", []),
    "logmel64": ("input feature: linear spectrogram -> log-mel, 64 mel bands", ["--feature", "logmel", "--n-mels", "64"]),
    "delta": ("input channels: 1 -> 2 (spectrogram + delta)", ["--delta"]),
    "tile": ("clip length handling: zero-pad -> repeat with random gaps; validation/test on all windows",
             ["--length-mode", "tile"]),
}

CONFIG_COLUMNS = ["feature", "n_mels", "delta", "length_mode", "crop_sec", "max_gap_sec", "model_name",
                  "epochs", "batch_size", "lr", "seed", "class_weights", "val_frac", "data_dir"]
METRIC_COLUMNS = ["best_epoch", "val_map3", "val_accuracy", "val_macro_f1", "val_loss",
                  "test_map3", "test_accuracy", "test_macro_f1", "test_loss"]


def write_csv(extra_by_run):
    rows = []
    for name, (changed, _) in RUNS.items():
        out = OUT_ROOT / name
        if not (out / "metrics.json").exists():
            continue
        config = json.loads((out / "config.json").read_text())
        metrics = json.loads((out / "metrics.json").read_text())
        row = {"run": name, "changed_vs_baseline": changed}
        row.update({k: config[k] for k in CONFIG_COLUMNS})
        row["best_epoch"] = metrics["best_epoch"]
        for split in ("val", "test"):
            row.update({f"{split}_{k}": round(metrics[split][k], 4) for k in ("map3", "accuracy", "macro_f1", "loss")})
        row.update(extra_by_run.get(name, {}))
        row["out_dir"] = str(out)
        rows.append(row)
    columns = ["run", "changed_vs_baseline"] + CONFIG_COLUMNS + METRIC_COLUMNS + ["train_minutes", "out_dir"]
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    timing_file = OUT_ROOT / "timing.json"
    timing = json.loads(timing_file.read_text()) if timing_file.exists() else {}

    for name, (_, extra) in RUNS.items():
        out = OUT_ROOT / name
        if not (out / "metrics.json").exists():
            print(f"\n=== {name} ===", flush=True)
            start = time.time()
            main(BASELINE_ARGS + extra + ["--num-workers", str(args.num_workers), "--out", str(out)])
            timing[name] = {"train_minutes": round((time.time() - start) / 60, 1)}
            timing_file.write_text(json.dumps(timing))
        write_csv(timing)
    write_csv(timing)
    print(f"\nSaved {CSV_PATH}")
