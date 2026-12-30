"""Run the full Markov music project from the command line.

The notebook is the main teaching file, but this script is useful when you want
to regenerate all outputs after adding MIDI files to data/raw_midi/.
"""

from collections import Counter
from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"
sys.path.append(str(SRC_DIR))

from data_processing import (  # noqa: E402
    load_and_clean_dataset,
    print_dataset_sanity_checks,
    train_test_split_sequences,
)
from encoding import (  # noqa: E402
    check_relative_round_trip,
    decode_sequence_relative,
    encode_sequences_relative,
)
from evaluation import (  # noqa: E402
    build_evaluation_table,
    create_all_plots,
    save_evaluation_results,
)
from listening_test import prepare_listening_test_samples  # noqa: E402
from markov_model import NthOrderMarkovChain  # noqa: E402
from midi_export import sequence_to_midi  # noqa: E402


def choose_common_starting_pitch(sequences):
    """Choose the most common first pitch from the training melodies."""
    starting_pitches = []

    for sequence in sequences:
        if len(sequence) > 0:
            starting_pitches.append(sequence[0][0])

    if len(starting_pitches) == 0:
        return 60

    return Counter(starting_pitches).most_common(1)[0][0]


def main():
    """Run loading, training, generation, evaluation, plotting, and exports."""
    raw_midi_dir = PROJECT_DIR / "data" / "raw_midi"
    output_dir = PROJECT_DIR / "output"

    summary_csv_path = output_dir / "results" / "dataset_summary.csv"
    evaluation_csv_path = output_dir / "results" / "evaluation_results.csv"

    print("Starting Markov music project pipeline.")
    print(f"Raw MIDI folder: {raw_midi_dir}")

    sequences, summary_table = load_and_clean_dataset(raw_midi_dir, summary_csv_path)

    if len(sequences) == 0:
        print("No usable MIDI sequences were found.")
        print("Place the Nottingham MIDI Dataset inside data/raw_midi/ and rerun.")
        return

    print_dataset_sanity_checks(sequences)

    train_sequences, test_sequences = train_test_split_sequences(sequences)

    if len(train_sequences) == 0:
        print("Training set is empty. Add more MIDI files and rerun.")
        return

    print("Checking relative encoding round trip on the first training sequence...")
    round_trip_ok = check_relative_round_trip(train_sequences[0])
    print(f"Relative encode/decode returns original: {round_trip_ok}")

    relative_train_sequences, train_seeds = encode_sequences_relative(train_sequences)

    order = 2
    generation_length = 100

    baseline_model = NthOrderMarkovChain(order=order, random_seed=42)
    baseline_model.fit(train_sequences)
    baseline_model.print_model_summary()

    relative_model = NthOrderMarkovChain(order=order, random_seed=42)
    relative_model.fit(relative_train_sequences)
    relative_model.print_model_summary()

    print("Generating main MIDI examples...")
    baseline_generated_sequence = baseline_model.generate(length=generation_length)

    chosen_seed = choose_common_starting_pitch(train_sequences)
    relative_generated_sequence = relative_model.generate(length=generation_length)
    decoded_relative_generated_sequence = decode_sequence_relative(
        relative_generated_sequence,
        chosen_seed,
    )

    sequence_to_midi(
        baseline_generated_sequence,
        output_dir / "midi" / "baseline_order2.mid",
    )
    sequence_to_midi(
        decoded_relative_generated_sequence,
        output_dir / "midi" / "relative_order2.mid",
    )

    print("Generating extra samples for evaluation and listening test...")
    baseline_samples = []
    relative_samples = []

    for sample_number in range(3):
        baseline_sample = baseline_model.generate(length=generation_length)
        relative_sample = relative_model.generate(length=generation_length)
        decoded_relative_sample = decode_sequence_relative(relative_sample, chosen_seed)

        baseline_samples.append(baseline_sample)
        relative_samples.append(decoded_relative_sample)

        sequence_to_midi(
            baseline_sample,
            output_dir / "midi" / f"baseline_order2_sample_{sample_number + 1}.mid",
        )
        sequence_to_midi(
            decoded_relative_sample,
            output_dir / "midi" / f"relative_order2_sample_{sample_number + 1}.mid",
        )

    evaluation_table = build_evaluation_table(
        train_sequences,
        [baseline_generated_sequence] + baseline_samples,
        [decoded_relative_generated_sequence] + relative_samples,
    )
    save_evaluation_results(evaluation_table, evaluation_csv_path)
    print(evaluation_table)

    create_all_plots(
        train_sequences,
        [baseline_generated_sequence] + baseline_samples,
        [decoded_relative_generated_sequence] + relative_samples,
        output_dir / "plots",
    )

    prepare_listening_test_samples(
        baseline_samples,
        relative_samples,
        output_dir / "listening_test",
    )

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
