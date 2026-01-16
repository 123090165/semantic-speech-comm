# eval.py
import os
import torch
import torchaudio
import matplotlib.pyplot as plt

from data.dataset import FSDDDataset
from models.model import SemanticCommModel
from losses.loss import SemanticSpeechLoss


@torch.no_grad()
def reconstruct_single(
    model,
    waveform,
    snr_db,
    device,
):
    """
    Reconstruct a single waveform at given SNR.
    """
    model.eval()

    x = waveform.unsqueeze(0).to(device)   # (1, 1, T)
    x_wave = x.squeeze(1)

    x_hat = model(
        x,
        snr_db=snr_db,
        teacher_audio=None,   # IMPORTANT: no teacher forcing
    )

    return x_hat.squeeze(0).cpu()


def main():
    # -----------------------------
    # Config
    # -----------------------------
    data_root = "data/fsdd"
    checkpoint_path = "checkpoints/semantic_comm.pt"
    sample_rate = 8000

    snr_list = [0, 5, 10, 15, 20]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("results/audio", exist_ok=True)

    # -----------------------------
    # Load model
    # -----------------------------
    model = SemanticCommModel().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    criterion = SemanticSpeechLoss()

    # -----------------------------
    # Load dataset (use 1 sample)
    # -----------------------------
    dataset = FSDDDataset(
        root_dir=data_root,
        sample_rate=sample_rate,
        duration=1.0,
    )

    waveform = dataset[0]      # (1, T)
    clean = waveform.squeeze(0)

    # Save clean reference
    torchaudio.save(
        "results/audio/clean.wav",
        clean.unsqueeze(0),
        sample_rate,
    )

    # -----------------------------
    # SNR Sweep
    # -----------------------------
    losses = []

    for snr in snr_list:
        recon = reconstruct_single(
            model,
            waveform,
            snr_db=snr,
            device=device,
        )

        loss = criterion(
            recon.unsqueeze(0),
            clean.unsqueeze(0),
        ).item()

        losses.append(loss)

        # Save reconstructed audio
        torchaudio.save(
            f"results/audio/recon_snr_{snr}dB.wav",
            recon.unsqueeze(0),
            sample_rate,
        )

        print(f"SNR {snr:>2} dB | Loss: {loss:.4f}")

    # -----------------------------
    # Plot SNR vs Loss
    # -----------------------------
    plt.figure()
    plt.plot(snr_list, losses, marker="o")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Reconstruction Loss")
    plt.title("Semantic Speech Communication Performance")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/snr_vs_loss.png")
    plt.show()


if __name__ == "__main__":
    main()
