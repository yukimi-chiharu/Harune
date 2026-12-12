from pathlib import Path

import torch
from torch.utils.data import DataLoader

from harune.models.LSTM import LSTMModel
from harune.training.losses import cross_entropy
from harune.data.pop909 import POP909Dataset


def main():
    torch.manual_seed(42)

    # Model configuration
    model_config = {
        "vocab_size": 128,
        "embedding_dim": 64,
        "hidden_dim": 128,
    }

    # Training configuration
    seq_len = 32
    batch_size = 64
    learning_rate = 0.001
    num_epochs = 20

    # Dataset
    dataset = POP909Dataset(
        root="data/raw/POP909-Dataset/POP909",
        seq_len=seq_len,
        stride=1,
        max_songs=100,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    print("Songs:", len(dataset.songs))
    print("Samples:", len(dataset))
    print("Steps per epoch:", len(loader))

    # Model
    model = LSTMModel(**model_config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0,
    )

    # Training
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0.0
        total_tokens = 0

        for x, y in loader:
            logits = model(x)
            loss = cross_entropy(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            num_tokens = y.numel()

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

        epoch_loss = total_loss / total_tokens

        print(
            f"Epoch {epoch + 1}/{num_epochs}: "
            f"Loss = {epoch_loss:.4f}"
        )

    # Checkpoint
    save_dir = Path("outputs")
    save_dir.mkdir(exist_ok=True)

    torch.save(
        {
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
        },
        save_dir / "music_lstm_v1_100.pt",
    )


if __name__ == "__main__":
    main()