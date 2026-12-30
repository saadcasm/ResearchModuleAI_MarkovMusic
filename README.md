# Extending Nth-Order Markov Chain Music Generation with Relative MIDI Encoding

This is a university research project for **Research Module in AI**.

The project is inspired by Walter Schulze and Brink van der Merwe's 2011 paper, **"Music Generation with Markov Models"**. The original paper describes the SuperWillow system, which includes several approaches such as Markov Chains, higher-order Markov Chains, Hidden Markov Models, and Prediction Suffix Automata.

This project does **not** reimplement the full SuperWillow system. It focuses on one explainable part: an nth-order Markov Chain for symbolic MIDI melody generation, then extends it with a seed-relative MIDI pitch encoding.

## Main Idea

The baseline model uses absolute MIDI pitch-duration tokens:

```python
[(60, "1"), (62, "1/2"), (64, "1/2")]
```

The extension uses the first pitch of a melody as a seed. Every later pitch is encoded as its distance from that first pitch:

```python
absolute = [(60, "1"), (62, "1/2"), (64, "1/2")]
seed = 60
relative = [(0, "1"), (2, "1/2"), (4, "1/2")]
```

This is **not** interval-to-previous-note encoding. It is offset-from-first-note encoding.

## Dataset

Use the Nottingham MIDI Dataset.

Place the dataset files inside:

```text
data/raw_midi/
```

The code searches recursively for `.mid` and `.midi` files, so subfolders are allowed.

## Project Structure

```text
ResearchModuleAI_MarkovMusic/
├── notebooks/
│   └── markov_music_project.ipynb
├── src/
│   ├── data_processing.py
│   ├── encoding.py
│   ├── markov_model.py
│   ├── midi_export.py
│   ├── evaluation.py
│   └── listening_test.py
├── data/
│   ├── raw_midi/
│   └── processed/
├── output/
│   ├── midi/
│   ├── plots/
│   ├── results/
│   └── listening_test/
├── requirements.txt
├── run_project.py
└── README.md
```

## Installation

Create a Python environment if desired, then install:

```bash
pip install -r requirements.txt
```

## Running the Notebook

The main file to show in class is:

```text
notebooks/markov_music_project.ipynb
```

Open it in Jupyter, then run the cells from top to bottom.

## Running the Python Pipeline

The notebook is the main project file, but the full process can also be run with:

```bash
python run_project.py
```

Run this command from the `ResearchModuleAI_MarkovMusic/` folder.

## Outputs

The project creates:

- `output/results/dataset_summary.csv`
- `output/results/evaluation_results.csv`
- `output/midi/baseline_order2.mid`
- `output/midi/relative_order2.mid`
- Extra generated MIDI samples
- `output/plots/pitch_distribution.png`
- `output/plots/duration_distribution.png`
- `output/plots/interval_distribution.png`
- `output/listening_test/sample_01.mid`, etc.
- `output/listening_test/sample_mapping_private.csv`

## Evaluation Metrics

The project compares generated music against the training data using:

- Note frequency distribution
- Duration distribution
- Interval distribution
- Pitch entropy
- Duration entropy
- Interval entropy
- Pitch Jensen-Shannon Divergence
- Duration Jensen-Shannon Divergence
- Interval Jensen-Shannon Divergence

Lower JSD means the generated distribution is more similar to the training distribution.

## Listening Test Questions

Suggested Google Forms questions:

1. Rate the musicality of this sample from 1 to 5.
2. Rate the naturalness of this sample from 1 to 5.
3. Which sample did you prefer overall?
4. Optional comment: What did you notice about the sample?

The listening-test MIDI files are anonymized. The private mapping is saved in:

```text
output/listening_test/sample_mapping_private.csv
```

## Limitations

- This project does not reimplement the full SuperWillow system.
- It focuses only on nth-order Markov melody generation.
- Chords are simplified by choosing the highest pitch if encountered.
- The relative encoding may lose tonal-centre information because it models offsets from the first note.
- Higher-order Markov models can suffer from data sparsity, especially with limited training data.
- Generated outputs may be limited by dataset quality and the simplicity of the model.
- The listening test sample size may be small and should be treated as informal.

## Main Files

- `src/data_processing.py`: MIDI loading, duration cleaning, sequence extraction, dataset cleaning.
- `src/encoding.py`: seed-relative MIDI encoding and decoding.
- `src/markov_model.py`: beginner-friendly nth-order Markov Chain implementation.
- `src/midi_export.py`: MIDI writing.
- `src/evaluation.py`: entropy, JSD, distributions, and plots.
- `src/listening_test.py`: anonymized listening-test sample creation.
