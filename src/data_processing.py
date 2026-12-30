"""Data loading and cleaning functions for MIDI melody sequences.

This module keeps the MIDI preparation steps separate from the Markov model.
Each melody is represented as a list of tokens:

    (pitch, duration)

where pitch is an integer MIDI pitch and duration is a cleaned string such as
"1/2", "1", or "4/3".
"""

from collections import Counter
from fractions import Fraction
from pathlib import Path

import pandas as pd
from music21 import chord, converter, note


def clean_duration(duration, max_denominator=24):
    """Convert a music21 duration into a stable fraction string.

    Input:
        duration: a music21 quarterLength value, often a float or Fraction.

    Output:
        A string such as "1/4", "1/2", "1", or "4/3".

    Why:
        Markov tokens need exact equality. Raw floating-point durations such as
        0.3333333333333333 are awkward as dictionary keys, so this project stores
        durations as simple fraction strings.
    """
    duration_fraction = Fraction(float(duration)).limit_denominator(max_denominator)

    if duration_fraction.denominator == 1:
        return str(duration_fraction.numerator)

    return f"{duration_fraction.numerator}/{duration_fraction.denominator}"


def find_midi_files(raw_midi_dir):
    """Recursively find .mid and .midi files in the raw dataset folder."""
    raw_midi_path = Path(raw_midi_dir)

    midi_files = []

    for file_path in raw_midi_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in [".mid", ".midi"]:
            midi_files.append(file_path)

    return sorted(midi_files)


def extract_pitch_duration_sequence(midi_file):
    """Extract a pitch-duration melody sequence from one MIDI file.

    Input:
        midi_file: path to a MIDI file.

    Output:
        A list of (pitch, duration) pairs.

    Notes:
        Nottingham folk melodies are mostly monophonic. If a chord appears, this
        code chooses the highest pitch as a simple melody approximation. This is
        intentionally simple and should be mentioned as a project limitation.
    """
    score = converter.parse(str(midi_file))
    flat_score = score.flatten()

    sequence = []

    for element in flat_score.notes:
        if isinstance(element, note.Note):
            midi_pitch = int(element.pitch.midi)
        elif isinstance(element, chord.Chord):
            midi_pitch = int(max(pitch.midi for pitch in element.pitches))
        else:
            continue

        duration = clean_duration(element.duration.quarterLength)
        sequence.append((midi_pitch, duration))

    return sequence


def is_good_sequence(sequence, min_length=20, min_pitch=40, max_pitch=95):
    """Return True if a sequence is usable for this small melody project.

    The cleaning rules are intentionally conservative:
    - remove empty sequences
    - remove very short sequences
    - remove files with pitches outside a reasonable melody range
    """
    if len(sequence) == 0:
        return False

    if len(sequence) < min_length:
        return False

    pitches = [pitch for pitch, duration in sequence]

    if min(pitches) < min_pitch:
        return False

    if max(pitches) > max_pitch:
        return False

    return True


def get_cleaning_reason(sequence, min_length=20, min_pitch=40, max_pitch=95):
    """Explain why a sequence was removed, or return an empty string."""
    if len(sequence) == 0:
        return "empty_sequence"

    if len(sequence) < min_length:
        return "too_short"

    pitches = [pitch for pitch, duration in sequence]

    if min(pitches) < min_pitch:
        return "pitch_too_low"

    if max(pitches) > max_pitch:
        return "pitch_too_high"

    return ""


def summarize_sequence(sequence):
    """Return number of notes and pitch range for one sequence."""
    if len(sequence) == 0:
        return 0, "", ""

    pitches = [pitch for pitch, duration in sequence]
    return len(sequence), min(pitches), max(pitches)


def load_and_clean_dataset(
    raw_midi_dir,
    summary_csv_path,
    min_length=20,
    min_pitch=40,
    max_pitch=95,
):
    """Load MIDI files, extract melodies, clean them, and save a summary CSV.

    Input:
        raw_midi_dir: folder containing the Nottingham MIDI Dataset.
        summary_csv_path: where to save a file-by-file cleaning summary.

    Output:
        clean_sequences: list of usable pitch-duration sequences.
        summary_table: pandas DataFrame with status information for each file.
    """
    midi_files = find_midi_files(raw_midi_dir)
    print(f"Total MIDI files found: {len(midi_files)}")

    clean_sequences = []
    summary_rows = []

    successfully_parsed = 0
    failed_files = 0
    removed_by_cleaning = 0

    for index, midi_file in enumerate(midi_files, start=1):
        if index % 25 == 0 or index == 1:
            print(f"Parsing file {index} of {len(midi_files)}: {midi_file.name}")

        try:
            sequence = extract_pitch_duration_sequence(midi_file)
            successfully_parsed += 1
        except Exception as error:
            failed_files += 1
            summary_rows.append(
                {
                    "file_name": str(midi_file),
                    "status": "failed",
                    "number_of_notes": 0,
                    "min_pitch": "",
                    "max_pitch": "",
                    "reason": str(error),
                }
            )
            continue

        number_of_notes, sequence_min_pitch, sequence_max_pitch = summarize_sequence(sequence)
        reason = get_cleaning_reason(sequence, min_length, min_pitch, max_pitch)

        if reason == "":
            clean_sequences.append(sequence)
            status = "kept"
            reason_text = ""
        else:
            removed_by_cleaning += 1
            status = "removed"
            reason_text = reason

        summary_rows.append(
            {
                "file_name": str(midi_file),
                "status": status,
                "number_of_notes": number_of_notes,
                "min_pitch": sequence_min_pitch,
                "max_pitch": sequence_max_pitch,
                "reason": reason_text,
            }
        )

    print(f"Successfully parsed files: {successfully_parsed}")
    print(f"Failed files: {failed_files}")
    print(f"Files removed due to cleaning: {removed_by_cleaning}")
    print(f"Final usable sequences: {len(clean_sequences)}")

    summary_columns = [
        "file_name",
        "status",
        "number_of_notes",
        "min_pitch",
        "max_pitch",
        "reason",
    ]
    summary_table = pd.DataFrame(summary_rows, columns=summary_columns)
    summary_csv_path = Path(summary_csv_path)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_table.to_csv(summary_csv_path, index=False)
    print(f"Dataset summary saved to: {summary_csv_path}")

    return clean_sequences, summary_table


def train_test_split_sequences(sequences, train_fraction=0.8, random_seed=42):
    """Shuffle sequences and split them into train and test sets."""
    import random

    shuffled_sequences = list(sequences)
    random_generator = random.Random(random_seed)
    random_generator.shuffle(shuffled_sequences)

    split_index = int(len(shuffled_sequences) * train_fraction)
    train_sequences = shuffled_sequences[:split_index]
    test_sequences = shuffled_sequences[split_index:]

    print(f"Training sequences: {len(train_sequences)}")
    print(f"Test sequences: {len(test_sequences)}")

    return train_sequences, test_sequences


def print_dataset_sanity_checks(sequences):
    """Print simple checks that help explain the cleaned dataset."""
    if len(sequences) == 0:
        print("No usable sequences were found.")
        return

    sequence_lengths = [len(sequence) for sequence in sequences]
    all_pitches = [pitch for sequence in sequences for pitch, duration in sequence]
    all_durations = [duration for sequence in sequences for pitch, duration in sequence]

    print(f"Number of usable melodies: {len(sequences)}")
    print(f"Shortest melody length: {min(sequence_lengths)} notes")
    print(f"Longest melody length: {max(sequence_lengths)} notes")
    print(f"Pitch range: {min(all_pitches)} to {max(all_pitches)}")
    print(f"Unique durations: {len(set(all_durations))}")

    common_durations = Counter(all_durations).most_common(10)
    print("Most common durations:")
    for duration, count in common_durations:
        print(f"  {duration}: {count}")
