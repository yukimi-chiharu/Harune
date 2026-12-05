from harune.music.score import Note, Score


class PitchTokenizer:
    vocab_size = 128

    def encode(self, score: Score) -> list[int]:
        notes = sorted(
            score.notes,
            key=lambda note: note.start,
        )

        return [note.pitch for note in notes]

    def decode(self, tokens: list[int]) -> Score:
        duration = 240

        notes = [
            Note(
                pitch=token,
                start=i * duration,
                duration=duration,
                velocity=80,
            )
            for i, token in enumerate(tokens)
        ]

        return Score(
            notes=notes,
            ticks_per_beat=480,
            bpm=120.0,
        )