from pathlib import Path

import torch

from harune.models.LSTM import LSTMModel
from harune.generation.sampler import generate
from harune.music.tokenizer import PitchTokenizer
from harune.music.midi import write_midi


def main():
    torch.manual_seed(42)

    name = "music_lstm_v1_100"

    # Load checkpoint
    checkpoint = torch.load(
        f"outputs/{name}.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = LSTMModel(**checkpoint["model_config"])

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # Generate tokens
    prompt = torch.tensor(
        [[60, 62, 64, 67]],
        dtype=torch.long,
    )

    tokens = generate(
        model,
        prompt=prompt,
        max_new_tokens=64,
        temperature=1.0,
    )

    pitches = tokens[0].tolist()
    print(pitches)

    # Decode tokens
    tokenizer = PitchTokenizer()
    score = tokenizer.decode(pitches)

    # Export MIDI
    Path("outputs").mkdir(exist_ok=True)
    write_midi(score, f"outputs/{name}.mid")


if __name__ == "__main__":
    main()