from collections import deque

import mido

from harune.music.score import Score, Note

def write_midi(
    score: Score,
    path
):
    midi = mido.MidiFile(
        ticks_per_beat=score.ticks_per_beat
    )

    track = mido.MidiTrack()
    midi.tracks.append(track)

    track.append(
        mido.MetaMessage(
            "set_tempo",
            tempo = mido.bpm2tempo(score.bpm),
            time = 0
        )
    )

    events = []

    for note in score.notes:
        events.append((
            note.start,
            mido.Message(
                "note_on",
                note = note.pitch,
                velocity = note.velocity,
            )
        ))

        events.append((
            note.start + note.duration,
            mido.Message(
                "note_off",
                note = note.pitch,
                velocity = 0,
            )
        ))

    events.sort(
        key = lambda e: (e[0], e[1].type != "note_off") # note_on first
    )

    cur_time = 0

    for abs_time, message in events:
        dt = abs_time - cur_time

        track.append(
            message.copy(time = dt)
        )

        cur_time += dt

    midi.save(path)

def read_midi(
    path, 
    track_name: str | None = None,
    *,
    allow_overlapping_notes: bool = False,
) -> Score:
    midi = mido.MidiFile(path)

    notes = []
    active_notes = {}

    current_time = 0
    bpm = 120.0

    if track_name is None:
        tracks = midi.tracks
    else:
        tracks = [
            track for track in midi.tracks
            if track.name == track_name
        ]

        if not tracks:
            raise ValueError(
                f"Track {track_name} not found in {path}"
            )

    for msg in mido.merge_tracks(tracks):
        current_time += msg.time

        if msg.type == "set_tempo":
            if current_time == 0:
                bpm = mido.tempo2bpm(msg.tempo)

        elif msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)

            if key in active_notes and not allow_overlapping_notes:
                raise ValueError("Overlapping same-pitch notes")

            if key not in active_notes:
                active_notes[key] = deque()
            active_notes[key].append((current_time, msg.velocity))

        elif (
            msg.type == "note_off"
            or (msg.type == "note_on" and msg.velocity == 0)
        ):
            key = (msg.channel, msg.note)

            if key not in active_notes:
                continue

            # A note-off closes the earliest still-active note for this key.
            pending = active_notes[key]
            start, velocity = pending.popleft()
            if not pending:
                del active_notes[key]

            notes.append(
                Note(
                    pitch=msg.note,
                    start=start,
                    duration=current_time - start,
                    velocity=velocity,
                )
            )

    if active_notes:
        raise ValueError("Unclosed notes")

    notes.sort(key=lambda note: note.start)

    return Score(
        notes=notes,
        ticks_per_beat=midi.ticks_per_beat,
        bpm=bpm,
    )
