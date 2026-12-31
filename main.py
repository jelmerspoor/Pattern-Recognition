"""
Entry point: trains and evaluates the CNN. The defaults are the baseline settings, so

    python main.py

runs the baseline. Other experiments only change arguments, e.g.

    python main.py --feature logmel --n-mels 128 --out results/logmel128

and `--delta` adds the delta features as a second input channel.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datahandler import FEATURES, get_datasets, LENGTH_MODES
from engine import class_weights, evaluate, fit
from model import POOLINGS, get_model
from plotting import plot_confusion_matrix, plot_loss, plot_map3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    data = p.add_argument_group("data")
    data.add_argument("--data-dir", default="FSDKaggle", help="folder with audio_train/ and audio_test/")
    data.add_argument("--meta-dir", default=None, help="folder with the label csvs (default: <data-dir>/meta)")
    data.add_argument("--val-frac", type=float, default=0.1, help="part of the train set used for validation")
    data.add_argument("--feature", choices=FEATURES, default="spec",
                      help="spec = linear spectrogram (baseline), logmel = log-mel spectrogram, "
                           "waveform = raw audio (PANN)")
    data.add_argument("--sample-rate", type=int, default=16000, help="resampling rate (PANN needs 32000)")
    data.add_argument("--n-mels", type=int, default=64, help="mel bands (only for --feature logmel)")

    data.add_argument("--delta", action=argparse.BooleanOptionalAction, default=False,
                      help="add the delta features as a 2nd input channel")
    data.add_argument("--crop-sec", type=float, default=5.0, help="length of every item in seconds")
    data.add_argument("--length-mode", choices=LENGTH_MODES, default="pad",
                      help="how to handle clips shorter than --crop-sec: pad with zeros or repeat with random gaps")
    data.add_argument("--max-gap-sec", type=float, default=0.5,
                      help="maximum random gap between repeats of a short clip (only for --length-mode tile)")

    train = p.add_argument_group("training")
    train.add_argument("--epochs", type=int, required=True)
    train.add_argument("--batch-size", type=int, required=True)
    train.add_argument("--lr", type=float, required=True, help="learning rate")
    train.add_argument("--seed", type=int, default=42, help="seed for the model init, shuffling and the split")
    train.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True,
                       help="class-weighted cross-entropy (--no-class-weights for plain cross-entropy)")

    model = p.add_argument_group("model")
    model.add_argument("--model_name", default="CNN2D_Baseline", help="CNN2D_Baseline, ResNet18 or PANN")
    model.add_argument("--backbone-lr", type=float,
                       help="separate learning rate for the pretrained backbone (PANN only)")
    model.add_argument("--pooling", choices=POOLINGS, default="avg",
                       help="global pooling before the classifier (combined = average + max)")

    run = p.add_argument_group("run")
    run.add_argument("--num-workers", type=int, default=0, help="data loading processes")
    run.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    run.add_argument("--out", default="results", help="folder for the weights, plots and predictions")
    
    args = p.parse_args(argv)
    if (args.model_name == "PANN") != (args.feature == "waveform"):
        p.error("PANN and --feature waveform go together")
    if args.model_name == "PANN" and args.sample_rate != 32000:
        p.error("PANN was pretrained on 32 kHz audio: use --sample-rate 32000")
    if args.backbone_lr is not None and args.model_name != "PANN":
        p.error("--backbone-lr is only for PANN")
    return args

def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    checkpoint = out_dir / "cnn_baseline.pth"

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # The datasets (train / validation split of the train set, plus the untouched test set)
    train_dataset, val_dataset, test_dataset, classes = get_datasets(
        args.data_dir, meta_dir=args.meta_dir, val_frac=args.val_frac, seed=args.seed,
        feature=args.feature, n_mels=args.n_mels, delta=args.delta,
        crop_sec=args.crop_sec, length_mode=args.length_mode, max_gap_sec=args.max_gap_sec,
        sample_rate=args.sample_rate
    )
    num_classes = len(classes)

    # The dataloaders
    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)

    # The model, criterion and optimizer we are using
    model = get_model(args.model_name, num_classes, in_channels=2 if args.delta else 1,
                      pooling=args.pooling).to(device)
    weight = class_weights(train_dataset.labels, num_classes).to(device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    if args.backbone_lr is None:
        params = model.parameters()
    else:  # pretrained backbone with its own, smaller learning rate; new classifier with --lr
        params = [{"params": model.backbone.parameters(), "lr": args.backbone_lr},
                  {"params": model.classifier.parameters()}]
    optimizer = torch.optim.Adam(params, lr=args.lr)

    # Training; the weights of the best epoch (validation MAP@3) end up in the checkpoint
    history, best_epoch, best_map3 = fit(
        model, train_loader, val_loader, criterion, optimizer, device, args.epochs, checkpoint
    )

    # Final evaluation of the best epoch on the validation and test set
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    results = {}
    for split, loader in (("val", val_loader), ("test", test_loader)):
        results[split] = evaluate(model, loader, criterion, device)
        r = results[split]
        print(f"Best epoch {best_epoch} | {split}: MAP@3 {r['map3']:.4f} | "
              f"accuracy {r['accuracy']:.4f} | macro F1 {r['macro_f1']:.4f}")
        # Kept for the error analysis
        np.savez(out_dir / f"{split}_predictions.npz", logits=r["logits"].numpy(), labels=r["labels"].numpy())

    metrics = {"best_epoch": best_epoch, "history": history}
    for split, r in results.items():
        metrics[split] = {k: float(r[k]) for k in ("loss", "map3", "accuracy", "macro_f1")}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    plot_loss(history, out_dir / "loss_per_epoch.png")
    plot_map3(history, out_dir / "map3_per_epoch.png")

    # Confusion matrix for the epoch with the highest validation MAP@3.
    val = results["val"]
    plot_confusion_matrix(
        val["labels"], val["logits"].argmax(dim=1), classes,
        f"Validation confusion matrix (epoch {best_epoch}, MAP@3 {best_map3:.4f})",
        out_dir / "confusion_matrix.png",
    )


if __name__ == "__main__":
    main()
