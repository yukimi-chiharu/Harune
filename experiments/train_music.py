from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from harune.models.LSTM import LSTMModel
from harune.training.losses import cross_entropy
from harune.data.pop909 import POP909Dataset


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("training deice ", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.set_float32_matmul_precision("high")

    # Model configuration
    model_config = {
        "vocab_size": 128,
        "embedding_dim": 256,
        "hidden_dim": 4096,
    }

    # Training configuration
    seq_len = 64
    batch_size = 256
    learning_rate = 0.001
    num_epochs = 20

    # Dataset
    dataset = POP909Dataset(
        root="data/raw/POP909-Dataset/POP909",
        seq_len=seq_len,
        stride=4,
        max_songs=None,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device == "cuda"),
        num_workers=0,
    )

    print("Songs:", len(dataset.songs))
    print("Samples:", len(dataset))
    print("Steps per epoch:", len(loader))

    # Model
    model = LSTMModel(**model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.0,
    )

    # Training
    model.train()

    # Checkpoint
    save_dir = Path("outputs")
    save_dir.mkdir(exist_ok=True)

    for epoch in range(num_epochs):
        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        total_loss = 0.0
        total_tokens = 0

        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = cross_entropy(logits, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # gredient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            num_tokens = y.numel()

            total_loss += loss.detach() * num_tokens
            total_tokens += num_tokens

        epoch_loss = (total_loss / total_tokens).item()

        print(
            f"Epoch {epoch + 1}/{num_epochs}: "
            f"Loss = {epoch_loss:.4f}"
        )

        # pref timer
        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        throughput = total_tokens / elapsed

        print(f"Elapsed: {elapsed:.2f} s")
        print(f"Throughput: {throughput:.0f} tokens/s")

        # memory
        print(
           f"Peak Memory: "
           f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
        )

        torch.save(
            {
                "model_config": model_config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "loss": epoch_loss,
            },
            save_dir / "music_lstm_gpu_latest.pt",
        )

if __name__ == "__main__":
    main()