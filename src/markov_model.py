"""A simple nth-order Markov Chain for symbolic music tokens."""

from collections import Counter, defaultdict
import random


class NthOrderMarkovChain:
    """Nth-order Markov Chain trained on sequences of tokens.

    A token is usually:
        (pitch, duration)

    The model learns how often each next token follows a context of n previous
    tokens. For example, with order=2, the context is the previous two notes.
    """

    def __init__(self, order=2, random_seed=42):
        """Create an empty Markov model."""
        self.order = order
        self.random_seed = random_seed
        self.random_generator = random.Random(random_seed)
        self.transition_counts = defaultdict(Counter)
        self.start_contexts = []
        self.total_transitions = 0

    def fit(self, sequences):
        """Train transition counts from a list of token sequences."""
        print(f"Training {self.order}-order Markov Chain...")

        self.transition_counts = defaultdict(Counter)
        self.start_contexts = []
        self.total_transitions = 0

        skipped_sequences = 0

        for sequence in sequences:
            if len(sequence) <= self.order:
                skipped_sequences += 1
                continue

            first_context = tuple(sequence[: self.order])
            self.start_contexts.append(first_context)

            for index in range(len(sequence) - self.order):
                context = tuple(sequence[index : index + self.order])
                next_token = sequence[index + self.order]

                self.transition_counts[context][next_token] += 1
                self.total_transitions += 1

        print(f"Training complete.")
        print(f"Contexts learned: {len(self.transition_counts)}")
        print(f"Total transitions learned: {self.total_transitions}")
        print(f"Sequences skipped because they were too short: {skipped_sequences}")

    def get_random_start_context(self):
        """Choose a random observed starting context."""
        if len(self.start_contexts) == 0:
            return None

        return self.random_generator.choice(self.start_contexts)

    def sample_from_counter(self, counter):
        """Sample one item from a Counter, using counts as weights."""
        tokens = list(counter.keys())
        weights = list(counter.values())
        return self.random_generator.choices(tokens, weights=weights, k=1)[0]

    def generate(self, length=100, start_context=None):
        """Generate a new token sequence from the trained model.

        If the current context was never seen during training, the model chooses
        a new random start context. This simple fallback reflects the sparsity
        problem that higher-order Markov models can have with small datasets.
        """
        if len(self.transition_counts) == 0:
            print("The model has no transitions. Train it before generating.")
            return []

        if start_context is None:
            current_context = self.get_random_start_context()
        else:
            current_context = tuple(start_context)

        if current_context is None:
            return []

        generated_sequence = list(current_context)

        while len(generated_sequence) < length:
            if current_context not in self.transition_counts:
                current_context = self.get_random_start_context()
                if current_context is None:
                    break

                generated_sequence.extend(list(current_context))
                generated_sequence = generated_sequence[:length]
                continue

            next_token = self.sample_from_counter(self.transition_counts[current_context])
            generated_sequence.append(next_token)

            current_context = tuple(generated_sequence[-self.order :])

        return generated_sequence[:length]

    def print_model_summary(self):
        """Print a short summary of the trained model."""
        print("Markov model summary")
        print(f"Order: {self.order}")
        print(f"Number of contexts: {len(self.transition_counts)}")
        print(f"Number of start contexts: {len(self.start_contexts)}")
        print(f"Total transitions: {self.total_transitions}")

        if len(self.transition_counts) > 0:
            branching_sizes = [
                len(next_token_counts)
                for next_token_counts in self.transition_counts.values()
            ]
            average_branching = sum(branching_sizes) / len(branching_sizes)
            print(f"Average next-token choices per context: {average_branching:.2f}")
