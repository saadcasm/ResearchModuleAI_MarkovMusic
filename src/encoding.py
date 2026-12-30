"""Absolute and relative pitch encoding helpers."""


def encode_sequence_relative(sequence):
    """Encode one melody as offsets from its first pitch.

    Input:
        [(60, "1"), (62, "1/2")]

    Output:
        relative_sequence = [(0, "1"), (2, "1/2")]
        seed = 60

    Important:
        This is seed-relative encoding, not interval-to-previous-note encoding.
    """
    if len(sequence) == 0:
        return [], None

    seed = sequence[0][0]
    relative_sequence = []

    for pitch, duration in sequence:
        relative_pitch = pitch - seed
        relative_sequence.append((relative_pitch, duration))

    return relative_sequence, seed


def decode_sequence_relative(relative_sequence, seed):
    """Decode a seed-relative melody back to absolute MIDI pitches."""
    if seed is None:
        return []

    decoded_sequence = []

    for relative_pitch, duration in relative_sequence:
        midi_pitch = seed + relative_pitch
        decoded_sequence.append((midi_pitch, duration))

    return decoded_sequence


def encode_sequences_relative(sequences):
    """Encode many melodies and keep their seed pitches."""
    relative_sequences = []
    seeds = []

    for sequence in sequences:
        relative_sequence, seed = encode_sequence_relative(sequence)
        relative_sequences.append(relative_sequence)
        seeds.append(seed)

    return relative_sequences, seeds


def check_relative_round_trip(sequence):
    """Check that relative encoding followed by decoding returns the original."""
    relative_sequence, seed = encode_sequence_relative(sequence)
    decoded_sequence = decode_sequence_relative(relative_sequence, seed)
    return decoded_sequence == sequence
