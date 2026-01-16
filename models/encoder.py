# models/encoder.py
import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    Waveform Encoder
    Input:  (B, 1, T)
    Output: (B, T_latent, latent_dim)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        latent_dim: int = 64,
    ):
        super().__init__()

        self.net = nn.Sequential(
            # 7x1 conv
            nn.Conv1d(in_channels, base_channels, kernel_size=7, padding=3),
            nn.ReLU(),

            # Downsample 1
            nn.Conv1d(base_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            # Downsample 2
            nn.Conv1d(base_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            # Downsample 3
            nn.Conv1d(base_channels, latent_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        """
        x: (B, 1, T)
        """
        z = self.net(x)        # (B, latent_dim, T_latent)
        z = z.transpose(1, 2) # (B, T_latent, latent_dim)
        return z
