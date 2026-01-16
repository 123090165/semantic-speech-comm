# losses/loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class STFTLoss(nn.Module):
    def __init__(
        self,
        n_fft,
        hop_length,
        win_length,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

        self.register_buffer(
            "window",
            torch.hann_window(win_length),
        )

    def forward(self, x, y):
        """
        x, y: (B, T)
        """
        X = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )

        Y = torch.stft(
            y,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )

        mag_x = torch.abs(X)
        mag_y = torch.abs(Y)

        return F.l1_loss(mag_x, mag_y)


class MultiScaleSTFTLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.stft_losses = nn.ModuleList([
            STFTLoss(256, 64, 256),
            STFTLoss(512, 128, 512),
            STFTLoss(1024, 256, 1024),
        ])

    def forward(self, x, y):
        """
        x, y: (B, T)
        """
        loss = 0.0
        for stft_loss in self.stft_losses:
            loss += stft_loss(x, y)

        return loss / len(self.stft_losses)


class SemanticSpeechLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.l1_loss = nn.L1Loss()
        self.stft_loss = MultiScaleSTFTLoss()

    def forward(self, x_hat, x):
        """
        x_hat, x: (B, 1, T)
        """
        x_hat = x_hat.squeeze(1)
        x = x.squeeze(1)

        loss_time = self.l1_loss(x_hat, x)
        loss_stft = self.stft_loss(x_hat, x)

        return loss_time + loss_stft
