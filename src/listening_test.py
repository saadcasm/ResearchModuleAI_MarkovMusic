"""Prepare anonymized MIDI files for a small human listening test."""

from pathlib import Path
import random

import pandas as pd

from midi_export import sequence_to_midi


def prepare_listening_test_samples(
    baseline_sequences,
    relative_sequences,
    output_dir,
    random_seed=42,
):
    """Save anonymized MIDI samples and a private mapping CSV.

    Input:
        baseline_sequences: generated absolute MIDI sequences.
        relative_sequences: generated relative-model sequences decoded to absolute MIDI.
        output_dir: folder for sample_01.mid, sample_02.mid, etc.

    Output:
        A pandas DataFrame mapping anonymous file names to system types.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = []

    for sequence in baseline_sequences:
        samples.append(("baseline_absolute", sequence))

    for sequence in relative_sequences:
        samples.append(("relative_seed_encoding", sequence))

    random_generator = random.Random(random_seed)
    random_generator.shuffle(samples)

    mapping_rows = []

    for index, (system_type, sequence) in enumerate(samples, start=1):
        sample_file_name = f"sample_{index:02d}.mid"
        sample_path = output_dir / sample_file_name

        sequence_to_midi(sequence, sample_path)

        mapping_rows.append(
            {
                "sample_file": sample_file_name,
                "system_type": system_type,
            }
        )

    mapping_table = pd.DataFrame(mapping_rows)
    mapping_path = output_dir / "sample_mapping_private.csv"
    mapping_table.to_csv(mapping_path, index=False)

    print(f"Saved listening test samples to: {output_dir}")
    print(f"Saved private sample mapping to: {mapping_path}")

    return mapping_table
