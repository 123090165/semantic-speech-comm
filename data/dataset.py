# data/dataset.py
import os
import glob
import torch
import soundfile as sf
import torch.nn.functional as F
from torch.utils.data import Dataset


class FSDDDataset(Dataset):
    """
    Free Spoken Digit Dataset (Waveform Only)
    """

    def __init__(
        self,
        root_dir: str,
        sample_rate: int = 8000,
        duration: float = 1.0,
    ):
        super().__init__()

        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration)

        wav_dir = os.path.join(root_dir, "recordings")
        self.wav_files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))

        if len(self.wav_files) == 0:
            raise RuntimeError(f"No wav files found in {wav_dir}")

    def __len__(self):
        return len(self.wav_files)

    def _load_audio(self, path):
        """
        Load wav file using soundfile (no torchaudio / ffmpeg dependency)
        """
        wav, sr = sf.read(path)  # wav: numpy array

        if sr != self.sample_rate:
            raise ValueError(
                f"Sample rate mismatch: expected {self.sample_rate}, got {sr}"
            )

        # Convert to mono if stereo
        if wav.ndim == 2:
            wav = wav.mean(axis=1)

        wav = torch.from_numpy(wav).float()  # (T,)

        # Pad or trim
        if wav.numel() < self.num_samples:
            wav = F.pad(wav, (0, self.num_samples - wav.numel()))
        else:
            wav = wav[:self.num_samples]

        # Normalize to [-1, 1]
        wav = wav / (wav.abs().max() + 1e-8)

        return wav.unsqueeze(0)  # (1, T)

    def __getitem__(self, idx):
        wav_path = self.wav_files[idx]
        wav = self._load_audio(wav_path)
        return wav


if __name__ == "__main__":
    # Sanity check
    dataset = FSDDDataset(root_dir="data/fsdd")
    x = dataset[0]
    print("Waveform shape:", x.shape)
