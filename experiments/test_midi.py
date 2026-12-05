from pathlib import Path

from harune.music.score import Note, Score
from harune.music.midi import write_midi


pitches = [60, 62, 64, 67, 64, 62, 60]
duration = 240

notes = [
    Note(
        pitch=pitch,
        start=i * duration,
        duration=duration,
    )
    for i, pitch in enumerate(pitches)
]

score = Score(notes=notes)

Path("outputs").mkdir(exist_ok=True)

write_midi(score, "outputs/test.mid")