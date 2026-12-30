"""
This module contains functions for preprocessing data; reading the audio 
files, extracting features, and preparing the data for training and testing.
Audio is handled as float32 numpy arrays in [-1, 1].
"""

import numpy as np
import soundfile as sf
import soxr
import librosa
import torch
from functools import lru_cache
from pathlib import Path


def _load_dir(directory):
    data = []
    for file in sorted(directory.glob("*.wav")):
        try:
            y, sr = sf.read(file, dtype="float32", always_2d=True)
            data.append((file.name, y, sr))
        except Exception as e:
            print(f"Error loading {file}: {e}")
    return data


def load_data(parent_dir):
    """
    Loads audio data from the specified parent directory. 
    It expects two subdirectories: 'audio_train' and 'audio_test', each containing .wav files.
    Returns two lists of (file name, samples [n_samples, n_channels], sample rate).
    """
    try:
        train_dir = Path(parent_dir).resolve() / "audio_train"
        test_dir = Path(parent_dir).resolve() / "audio_test"
    except Exception as e:
        print(f"Error resolving paths: {e}")
        exit(1)
    if (not train_dir.exists()) or (not test_dir.exists()):
        print(f"Error: One or both directories do not exist: {train_dir}, {test_dir}")
        exit(1)

    return _load_dir(train_dir), _load_dir(test_dir)


def preprocess_audio_file(y, sr, target_sr=16000):
    """
    Preprocesses a single audio file: mono, resampled to target_sr, float32.
    """
    y = y.mean(axis=1) if y.ndim == 2 else y  # Convert to mono

    if sr != target_sr:
        y = soxr.resample(y, sr, target_sr)  # Resample to 16k

    return y.astype(np.float32, copy=False)


def set_audio_length(y, target_length):
    """
    Sets the length (in samples) of the audio to target_length by padding or trimming.
    """
    current_length = len(y)
    if current_length < target_length:
        # Pad with silence
        y = np.pad(y, (0, target_length - current_length))
    elif current_length > target_length:
        # Trim to target length
        y = y[:target_length]
    return y


def audio_to_spectrogram(
    y,
    n_fft: int = 1024,
    hop_length: int = 256,
    to_db: bool = True,
):
    """
    Converts a raw audio signal (float32 mono array) to a spectrogram.
    """
    spectrogram = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    spectrogram = np.abs(spectrogram)

    if to_db:
        spectrogram = librosa.amplitude_to_db(spectrogram, ref=np.max)

    return spectrogram


def tile_audio(y, target_length, max_gap_sec, generator=None):
    """
    Fills target_length samples by repeating the clip y, with a random silence of 0..max_gap
    samples between the repeats. Only complete repeats are added; whatever is left at the end
    stays silent. The clip must not be longer than target_length.
    """
    out = np.zeros(target_length, dtype=np.float32)
    pos = 0
    while True:
        out[pos : pos + len(y)] = y
        pos += len(y) + torch.randint(0, max_gap_sec + 1, (1,), generator=generator).item()
        if pos + len(y) > target_length:
            return out


def add_delta_channel(spec):
    """
    Stacks the delta (frame to frame change along time) of a spectrogram [freq, time] on top of
    it, giving [2, freq, time] with channel 0 the spectrogram and channel 1 its delta.
    """
    return np.stack([spec, librosa.feature.delta(spec, axis=-1)])


@lru_cache(maxsize=None)
def _mel_filterbank(sr, n_fft, n_mels):
    """The mel filterbank only depends on these settings, so it is built once instead of per clip."""
    return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)


def audio_to_log_mel_spectrogram(
    y,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 64,
    to_db: bool = True,
):
    """
    Converts a raw audio signal (float32 mono array) to a log-mel spectrogram.
    """
    power_spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2

    mel_fb = _mel_filterbank(sr, n_fft, n_mels)
    mel_spec = mel_fb @ power_spec

    if to_db:
        return librosa.power_to_db(mel_spec, ref=np.max)
    return np.log(mel_spec + 1e-10)