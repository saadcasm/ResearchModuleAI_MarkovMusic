"""Functions for exporting generated pitch-duration sequences to MIDI."""

from fractions import Fraction
from pathlib import Path

from music21 import instrument, metadata, note, stream, tempo


def duration_string_to_quarter_length(duration_string):
    """Convert a cleaned duration string back to a music21 quarter length."""
    if "/" in duration_string:
        return float(Fraction(duration_string))

    return float(duration_string)


def sequence_to_midi(sequence, output_path, tempo_bpm=120):
    """Write a pitch-duration sequence to a MIDI file.

    Input:
        sequence: list of (pitch, duration) tokens.
        output_path: destination .mid file path.

    Output:
        The saved MIDI path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    melody_stream = stream.Stream()
    melody_stream.metadata = metadata.Metadata()
    melody_stream.metadata.title = output_path.stem
    melody_stream.append(tempo.MetronomeMark(number=tempo_bpm))
    melody_stream.append(instrument.Piano())

    clipped_notes = 0

    for pitch, duration_string in sequence:
        midi_pitch = int(round(pitch))

        if midi_pitch < 0:
            midi_pitch = 0
            clipped_notes += 1
        elif midi_pitch > 127:
            midi_pitch = 127
            clipped_notes += 1

        quarter_length = duration_string_to_quarter_length(duration_string)
        melody_note = note.Note(midi_pitch)
        melody_note.duration.quarterLength = quarter_length
        melody_stream.append(melody_note)

    if clipped_notes > 0:
        print(f"Warning: clipped {clipped_notes} notes to the MIDI range 0-127.")

    melody_stream.write("midi", fp=str(output_path))
    print(f"Saved MIDI file: {output_path}")

    return output_path
