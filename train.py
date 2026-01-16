# train.py
import os
import random
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm  # ← 新增

from data.dataset import FSDDDataset
from models.model import SemanticCommModel
from losses.loss import SemanticSpeechLoss


def train():
    # -----------------------------
    # Config
    # -----------------------------
    data_root = "data/fsdd"
    sample_rate = 8000
    batch_size = 8
    num_epochs = 20
    lr = 1e-4
    snr_min = 0
    snr_max = 20

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # Dataset & DataLoader
    # -----------------------------
    dataset = FSDDDataset(
        root_dir=data_root,
        sample_rate=sample_rate,
        duration=1.0,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )

    # -----------------------------
    # Model & Loss
    # -----------------------------
    model = SemanticCommModel().to(device)
    criterion = SemanticSpeechLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # -----------------------------
    # Training Loop
    # -----------------------------
    model.train()

    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0

        pbar = tqdm(
            loader,
            desc=f"Epoch [{epoch:03d}/{num_epochs}]",
            leave=False,
        )

        for batch_idx, x in enumerate(pbar):
            x = x.to(device)           # (B, 1, T)
            x_wave = x.squeeze(1)      # (B, T)

            # Random SNR for this batch
            snr_db = random.uniform(snr_min, snr_max)

            # Forward
            x_hat = model(
                x,
                snr_db=snr_db,
                teacher_audio=x_wave
            )

            # Loss
            loss = criterion(x_hat, x_wave)

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # Update progress bar
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                snr=f"{snr_db:.1f}dB",
            )

        avg_loss = epoch_loss / len(loader)
        print(
            f"Epoch [{epoch:03d}/{num_epochs}] "
            f"Loss: {avg_loss:.4f}"
        )

    # -----------------------------
    # Save model
    # -----------------------------
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/semantic_comm.pt")
    print("Model saved to checkpoints/semantic_comm.pt")


if __name__ == "__main__":
    train()
