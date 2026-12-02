import soundfile as sf
import torch
from torch.utils.data import Dataset

class LazyAudioDataset(Dataset):
    def __init__(self, file_paths, labels, sample_rate=16000, crop_sec=5):
        self.file_paths = file_paths
        self.labels = labels
        self.crop_samples = int(sample_rate * crop_sec) # Number of samples to crop from each audio file

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        info = sf.info(path)
        total_frames = info.frames

        # Load the audio file at a random starting point, ensuring we don't exceed the total frames
        if (total_frames > self.crop_samples):
            start_frame = torch.randint(0, total_frames - self.crop_samples, (1,)).item()
            wav, _ = sf.read(path, start=start_frame, frames=self.crop_samples, dtype='float32')
        else:
            wav, _ = sf.read(path, dtype='float32')
            pad = self.crop_samples - total_frames
            wav = torch.nn.functional.pad(torch.tensor(wav), (0, pad)).numpy()

        return torch.from_numpy(wav), self.labels[idx]