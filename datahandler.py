"""
Dataset glue between the raw FSDKaggle2018 files, preprocessing.py and the model.
Usage in the baseline:

    train_dataset, val_dataset, test_dataset, classes = get_datasets("FSDKaggle")
"""

import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

import preprocessing as pp

SAMPLE_RATE = 16000
CROP_SEC = 5
FEATURES = ("spec", "logmel")


class LazyAudioDataset(Dataset):
    """
    Reads one clip from disk per item and returns (spectrogram [channels, freq, time], label).
    Training items get a random crop; validation/test items always use the start of the
    clip (zero-padded if shorter), so evaluation is deterministic.
    """
    def __init__(self, file_paths, labels, train=False, sample_rate=SAMPLE_RATE, crop_sec=CROP_SEC,
                 feature="spec", n_mels=64, delta=False):
        if feature not in FEATURES:
            raise ValueError(f"feature must be one of {FEATURES}, got {feature!r}")
        self.file_paths = file_paths
        self.labels = labels
        self.train = train
        self.feature = feature  # "spec" (linear spectrogram) or "logmel"
        self.n_mels = n_mels
        self.delta = delta  # add the delta of the spectrogram as a 2nd channel
        self.sample_rate = sample_rate
        self.crop_sec = crop_sec
        self.crop_samples = int(sample_rate * crop_sec)  # Samples per item after resampling

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        info = sf.info(path)
        sr = info.samplerate
        native_crop = int(self.crop_sec * sr)  # Crop length in the file's own sample rate

        # Only read the part we need (random start for training, clip start otherwise)
        start = 0
        if self.train and info.frames > native_crop:
            start = torch.randint(0, info.frames - native_crop + 1, (1,)).item()
        wav, _ = sf.read(path, start=start, frames=native_crop, dtype="float32", always_2d=True)

        wav = pp.preprocess_audio_file(wav, sr, target_sr=self.sample_rate)  # mono + resample
        wav = pp.set_audio_length(wav, self.crop_samples)  # zero-pad short clips
        if self.feature == "logmel":
            spec = pp.audio_to_log_mel_spectrogram(wav, sr=self.sample_rate, n_mels=self.n_mels)
        else:
            spec = pp.audio_to_spectrogram(wav)  # [freq, time]

        spec = pp.add_delta_channel(spec) if self.delta else spec[None]  # [channels, freq, time]

        return torch.from_numpy(spec).float(), self.labels[idx]


def _read_labels(csv_path, audio_dir):
    """Returns [(path, label name)] for the rows of a metadata csv whose wav exists in audio_dir."""
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            path = audio_dir / row["fname"]
            if path.exists():  # also makes data_subset work with the full csv
                rows.append((str(path), row["label"]))
    return rows


def get_datasets(data_dir="FSDKaggle", meta_dir=None, val_frac=0.1, seed=0, dry_run=False,
                 feature="spec", n_mels=64, delta=False):
    """
    Builds the train / validation / test datasets.

    data_dir contains audio_train/ and audio_test/. meta_dir contains the FSDKaggle2018 metadata
    (train_post_competition.csv and test_post_competition_scoring_clips.csv), default data_dir/meta.
    The validation set is a stratified part of the train set; the test set is left untouched.
    dry_run=True skips the csv files and assigns random dummy labels, only for checking that
    the pipeline runs end to end. feature is "spec" (linear spectrogram, the baseline) or
    "logmel" (n_mels mel bands). delta=True adds the delta features as a 2nd channel.
    """
    data_dir = Path(data_dir)
    train_dir, test_dir = data_dir / "audio_train", data_dir / "audio_test"

    if dry_run:
        rng = np.random.default_rng(seed)
        classes = [f"dummy_{i}" for i in range(41)]
        train_rows = [(str(p), classes[rng.integers(41)]) for p in sorted(train_dir.glob("*.wav"))]
        test_rows = [(str(p), classes[rng.integers(41)]) for p in sorted(test_dir.glob("*.wav"))]
    else:
        meta_dir = Path(meta_dir) if meta_dir else data_dir / "meta"
        train_csv = meta_dir / "train_post_competition.csv"
        test_csv = meta_dir / "test_post_competition_scoring_clips.csv"
        for c in (train_csv, test_csv):
            if not c.exists():
                raise FileNotFoundError(f"{c} not found; download FSDKaggle2018.meta from Zenodo")
        train_rows = _read_labels(train_csv, train_dir)
        test_rows = _read_labels(test_csv, test_dir)
        classes = sorted({label for _, label in _read_all_labels(train_csv)})

    class_to_idx = {c: i for i, c in enumerate(classes)}
    paths = [p for p, _ in train_rows]
    labels = [class_to_idx[l] for _, l in train_rows]

    # Stratify when every class has at least 2 clips (not the case for a tiny subset)
    counts = np.bincount(labels, minlength=len(classes))
    stratify = labels if counts[counts > 0].min() >= 2 and len(classes) <= len(labels) * val_frac else None
    tr_p, va_p, tr_l, va_l = train_test_split(
        paths, labels, test_size=val_frac, random_state=seed, stratify=stratify
    )

    feat = dict(feature=feature, n_mels=n_mels, delta=delta)
    train_dataset = LazyAudioDataset(tr_p, tr_l, train=True, **feat)
    val_dataset = LazyAudioDataset(va_p, va_l, **feat)
    test_dataset = LazyAudioDataset(
        [p for p, _ in test_rows], [class_to_idx[l] for _, l in test_rows], **feat
    )
    return train_dataset, val_dataset, test_dataset, classes


def _read_all_labels(csv_path):
    """Label names of every row (used for the class list, so it is the same for subset and full data)."""
    with open(csv_path, newline="") as f:
        return [(row["fname"], row["label"]) for row in csv.DictReader(f)]
