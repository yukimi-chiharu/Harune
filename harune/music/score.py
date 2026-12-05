from dataclasses import dataclass

@dataclass
class Note:
    pitch: int
    start: int
    duration: int
    velocity: int = 80


@dataclass
class Score:
    notes: list[Note]
    ticks_per_beat: int = 480
    bpm: float = 120.0