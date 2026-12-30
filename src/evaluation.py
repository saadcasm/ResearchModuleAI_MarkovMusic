"""Statistical evaluation and plotting for generated music."""

from collections import Counter
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from midi_export import duration_string_to_quarter_length


def get_pitches(sequences):
    """Return all pitches from a list of pitch-duration sequences."""
    pitches = []

    for sequence in sequences:
        for pitch, duration in sequence:
            pitches.append(pitch)

    return pitches


def get_durations(sequences):
    """Return all duration strings from a list of pitch-duration sequences."""
    durations = []

    for sequence in sequences:
        for pitch, duration in sequence:
            durations.append(duration)

    return durations


def get_intervals(sequence):
    """Return melodic intervals between consecutive pitches in one sequence."""
    intervals = []

    for index in range(len(sequence) - 1):
        current_pitch = sequence[index][0]
        next_pitch = sequence[index + 1][0]
        intervals.append(next_pitch - current_pitch)

    return intervals


def get_all_intervals(sequences):
    """Return intervals from every sequence in a list."""
    intervals = []

    for sequence in sequences:
        intervals.extend(get_intervals(sequence))

    return intervals


def calculate_distribution(values):
    """Convert a list of values into a probability distribution dictionary."""
    if len(values) == 0:
        return {}

    counts = Counter(values)
    total = sum(counts.values())

    distribution = {}
    for value, count in counts.items():
        distribution[value] = count / total

    return distribution


def calculate_entropy(values):
    """Calculate Shannon entropy in bits for a list of values."""
    distribution = calculate_distribution(values)

    entropy = 0.0
    for probability in distribution.values():
        entropy -= probability * math.log2(probability)

    return entropy


def calculate_jsd(values_a, values_b, epsilon=1e-12):
    """Calculate Jensen-Shannon Divergence between two value lists.

    Lower values mean the two distributions are more similar.
    """
    distribution_a = calculate_distribution(values_a)
    distribution_b = calculate_distribution(values_b)

    all_values = sorted(set(distribution_a.keys()) | set(distribution_b.keys()))

    if len(all_values) == 0:
        return 0.0

    probabilities_a = np.array(
        [distribution_a.get(value, 0.0) + epsilon for value in all_values],
        dtype=float,
    )
    probabilities_b = np.array(
        [distribution_b.get(value, 0.0) + epsilon for value in all_values],
        dtype=float,
    )

    probabilities_a = probabilities_a / probabilities_a.sum()
    probabilities_b = probabilities_b / probabilities_b.sum()
    midpoint = 0.5 * (probabilities_a + probabilities_b)

    kl_a = np.sum(probabilities_a * np.log2(probabilities_a / midpoint))
    kl_b = np.sum(probabilities_b * np.log2(probabilities_b / midpoint))

    return float(0.5 * (kl_a + kl_b))


def build_evaluation_table(
    reference_sequences,
    baseline_generated_sequences,
    relative_generated_sequences,
):
    """Create a pandas table with entropy and JSD results.

    The reference sequences should normally be the held-out test set.
    This means the generated music is compared against melodies that were
    not used during model training.
    """
    reference_pitches = get_pitches(reference_sequences)
    baseline_pitches = get_pitches(baseline_generated_sequences)
    relative_pitches = get_pitches(relative_generated_sequences)

    reference_durations = get_durations(reference_sequences)
    baseline_durations = get_durations(baseline_generated_sequences)
    relative_durations = get_durations(relative_generated_sequences)

    reference_intervals = get_all_intervals(reference_sequences)
    baseline_intervals = get_all_intervals(baseline_generated_sequences)
    relative_intervals = get_all_intervals(relative_generated_sequences)

    rows = [
        {
            "system": "reference_test_data",
            "pitch_entropy": calculate_entropy(reference_pitches),
            "duration_entropy": calculate_entropy(reference_durations),
            "interval_entropy": calculate_entropy(reference_intervals),
            "pitch_jsd_vs_reference": 0.0,
            "duration_jsd_vs_reference": 0.0,
            "interval_jsd_vs_reference": 0.0,
        },
        {
            "system": "baseline_absolute",
            "pitch_entropy": calculate_entropy(baseline_pitches),
            "duration_entropy": calculate_entropy(baseline_durations),
            "interval_entropy": calculate_entropy(baseline_intervals),
            "pitch_jsd_vs_reference": calculate_jsd(reference_pitches, baseline_pitches),
            "duration_jsd_vs_reference": calculate_jsd(
                reference_durations, baseline_durations
            ),
            "interval_jsd_vs_reference": calculate_jsd(
                reference_intervals, baseline_intervals
            ),
        },
        {
            "system": "relative_seed_encoding",
            "pitch_entropy": calculate_entropy(relative_pitches),
            "duration_entropy": calculate_entropy(relative_durations),
            "interval_entropy": calculate_entropy(relative_intervals),
            "pitch_jsd_vs_reference": calculate_jsd(reference_pitches, relative_pitches),
            "duration_jsd_vs_reference": calculate_jsd(
                reference_durations, relative_durations
            ),
            "interval_jsd_vs_reference": calculate_jsd(
                reference_intervals, relative_intervals
            ),
        },
    ]

    return pd.DataFrame(rows)


def save_evaluation_results(evaluation_table, output_csv_path):
    """Save evaluation metrics to CSV."""
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_table.to_csv(output_csv_path, index=False)
    print(f"Saved evaluation results: {output_csv_path}")


def sort_distribution_values(values):
    """Sort labels for plotting, including fraction duration strings."""
    if len(values) == 0:
        return []

    first_value = values[0]

    if isinstance(first_value, str):
        return sorted(set(values), key=duration_string_to_quarter_length)

    return sorted(set(values))


def plot_distribution_comparison(
    reference_values,
    baseline_values,
    relative_values,
    title,
    x_label,
    output_path,
):
    """Create a grouped bar plot comparing three distributions."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_values = sort_distribution_values(
        list(reference_values) + list(baseline_values) + list(relative_values)
    )

    reference_distribution = calculate_distribution(reference_values)
    baseline_distribution = calculate_distribution(baseline_values)
    relative_distribution = calculate_distribution(relative_values)

    x_positions = np.arange(len(all_values))
    bar_width = 0.28

    reference_heights = [reference_distribution.get(value, 0.0) for value in all_values]
    baseline_heights = [baseline_distribution.get(value, 0.0) for value in all_values]
    relative_heights = [relative_distribution.get(value, 0.0) for value in all_values]

    plt.figure(figsize=(12, 5))
    plt.bar(
        x_positions - bar_width,
        reference_heights,
        width=bar_width,
        label="Reference Test Data",
    )
    plt.bar(x_positions, baseline_heights, width=bar_width, label="Baseline")
    plt.bar(
        x_positions + bar_width,
        relative_heights,
        width=bar_width,
        label="Relative",
    )

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Probability")
    plt.xticks(x_positions, [str(value) for value in all_values], rotation=90)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Saved plot: {output_path}")


def create_all_plots(
    reference_sequences,
    baseline_generated_sequences,
    relative_generated_sequences,
    output_dir,
):
    """Create pitch, duration, and interval comparison plots.

    The reference sequences should normally be the held-out test set.
    """
    output_dir = Path(output_dir)

    plot_distribution_comparison(
        get_pitches(reference_sequences),
        get_pitches(baseline_generated_sequences),
        get_pitches(relative_generated_sequences),
        "Pitch Distribution Comparison",
        "MIDI pitch",
        output_dir / "pitch_distribution.png",
    )

    plot_distribution_comparison(
        get_durations(reference_sequences),
        get_durations(baseline_generated_sequences),
        get_durations(relative_generated_sequences),
        "Duration Distribution Comparison",
        "Duration in quarter lengths",
        output_dir / "duration_distribution.png",
    )

    plot_distribution_comparison(
        get_all_intervals(reference_sequences),
        get_all_intervals(baseline_generated_sequences),
        get_all_intervals(relative_generated_sequences),
        "Interval Distribution Comparison",
        "Interval in semitones",
        output_dir / "interval_distribution.png",
    )