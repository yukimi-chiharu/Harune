from pathlib import Path

import torch
from torch.utils.data import Dataset

from harune.music.midi import read_midi
from harune.music.tokenizer import PitchTokenizer


class POP909Dataset(Dataset):
    def __init__(
        self,
        root,
        seq_len: int = 32,
        stride: int = 1,
        max_songs: int | None = None,
    ):
        self.seq_len = seq_len
        self.tokenizer = PitchTokenizer()

        self.songs = []
        self.samples = []

        root = Path(root)

        paths = sorted(root.glob("*/*.mid"))

        # Only use the canonical MIDI of each song.
        paths = [
            path for path in paths
            if path.stem == path.parent.name
        ]

        if max_songs is not None:
            paths = paths[:max_songs]

        for path in paths:
            score = read_midi(
                path,
                track_name="MELODY",
                allow_overlapping_notes=True,
            )

            tokens = torch.tensor(
                self.tokenizer.encode(score),
                dtype=torch.long,
            )

            if len(tokens) < seq_len + 1:
                continue

            song_id = len(self.songs)
            self.songs.append(tokens)

            for start in range(
                0, len(tokens) - seq_len, stride
            ):
                self.samples.append((song_id, start))

        if not self.samples:
            raise ValueError("No training samples found")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        song_id, start = self.samples[index]

        tokens = self.songs[song_id]

        x = tokens[start : start + self.seq_len]

        y = tokens[
            start + 1 : start + self.seq_len + 1
        ]

        return x, y
