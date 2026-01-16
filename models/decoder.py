# models/decoder.py
import torch
import torch.nn as nn


class ARDecoder(nn.Module):
    """
    Autoregressive waveform decoder
    Predict one waveform chunk per step
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 256,
        chunk_size: int = 80,
        num_layers: int = 1,
    ):
        super().__init__()

        self.chunk_size = chunk_size

        self.gru = nn.GRU(
            input_size=latent_dim + chunk_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.proj = nn.Linear(hidden_dim, chunk_size)

    def forward(self, z, teacher_audio=None):
        """
        z: (B, T_latent, latent_dim)  <-- encoder output
        teacher_audio: (B, 1, T_wave)
        """
        B = z.size(0)
        device = z.device

        if teacher_audio is not None:
            T_wave = teacher_audio.size(-1)
            num_steps = T_wave // self.chunk_size
            teacher_chunks = teacher_audio.view(
                B, num_steps, self.chunk_size
            )
        else:
            num_steps = z.size(1)
            teacher_chunks = None

        h = None
        prev_chunk = torch.zeros(
            B, self.chunk_size, device=device
        )

        outputs = []

        for t in range(num_steps):
            z_t = z[:, min(t, z.size(1) - 1), :]  # (B, latent_dim)

            gru_input = torch.cat(
                [z_t, prev_chunk], dim=-1
            ).unsqueeze(1)  # (B, 1, D)

            out, h = self.gru(gru_input, h)
            pred_chunk = self.proj(out.squeeze(1))  # (B, chunk_size)

            outputs.append(pred_chunk)

            if teacher_chunks is not None:
                prev_chunk = teacher_chunks[:, t, :]
            else:
                prev_chunk = pred_chunk

        outputs = torch.stack(outputs, dim=1)  # (B, num_steps, chunk)
        outputs = outputs.reshape(B, 1, -1)    # (B, 1, T_wave)

        return outputs
