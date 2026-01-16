# models/model.py
import torch
import torch.nn as nn

from models.encoder import Encoder
from models.decoder import ARDecoder
from models.channel import AWGNChannel


class SemanticCommModel(nn.Module):
    """
    End-to-End Semantic Speech Communication Model
    Encoder → Channel → Autoregressive Decoder
    """

    def __init__(self):
        super().__init__()

        # ---------------- Encoder ----------------
        self.encoder = Encoder(
            in_channels=1,
            base_channels=64,
            latent_dim=64,
        )

        # ---------------- Channel ----------------
        self.channel = AWGNChannel()

        # ---------------- Decoder ----------------
        self.decoder = ARDecoder(
            latent_dim=64,      # ← 必须显式传
            hidden_dim=256,
            chunk_size=80,
            num_layers=1,
        )

    def forward(self, x, snr_db=20, teacher_audio=None):
        """
        x: (B, 1, T)
        """
        z = self.encoder(x)               # (B, T_latent, latent_dim)
        z_noisy = self.channel(z, snr_db) # Channel corruption
        x_hat = self.decoder(z_noisy, teacher_audio)
        return x_hat
