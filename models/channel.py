# models/channel.py
import torch
import torch.nn as nn


class AWGNChannel(nn.Module):
    """
    Additive White Gaussian Noise (AWGN) Channel
    Operates on continuous latent representations.
    """

    def __init__(self):
        super().__init__()

    def forward(self, z: torch.Tensor, snr_db: float) -> torch.Tensor:
        """
        z: (B, C, T)
        snr_db: signal-to-noise ratio in dB
        """
        if snr_db is None:
            return z

        # Compute signal power
        power = z.pow(2).mean()

        # Convert SNR from dB to linear
        snr_linear = 10 ** (snr_db / 10.0)

        # Noise power
        noise_power = power / snr_linear

        # Generate Gaussian noise
        noise = torch.randn_like(z) * torch.sqrt(noise_power)

        return z + noise


if __name__ == "__main__":
    # Sanity check
    z = torch.randn(2, 256, 2000)
    channel = AWGNChannel()

    z_noisy = channel(z, snr_db=10)
    print("Latent power :", z.pow(2).mean().item())
    print("Noisy power  :", z_noisy.pow(2).mean().item())
