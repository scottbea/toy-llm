# toy-llm

A trivial, fully-from-scratch large language model built in Python — small enough to read end to end, customize, and train in seconds.

## Purpose

### The Problem

- Developers need to build from scratch to truly learn AI.
- Even "tiny" models have over 1 billion parameters.
- Training these models can cost $10k+ and more.
- Most LLM codebases are complex and intricate.

### The Solution

- A trivial LLM built from scratch in Python.
- Based on "Dick and Jane"-style early-reader text ("see spot run").
- Only 68 distinct vocabulary words with a minimalist architecture.
- Easy to understand, customize, and train in seconds.

> Note: This uses synthetic early-reader-style text, not the original copyrighted books.

## Core Features & Implementation

### Processing & Embeddings

- Tokenization
- Word (token) embedding
- Positional embedding

### Transformer Core

- Causal single-head self-attention
- Residual connections
- Layer normalization

### Training & Logic

- Backpropagation & feed-forward network
- GeLU activation & softmax scaling
- Next-token prediction

## Project Layout

The code is split into small, single-purpose modules that mirror the pieces of a
language model:

```
toy_llm/
├── __init__.py   # public API re-exports
├── config.py     # Config: all hyper-parameters
├── vocab.py      # Vocab: the 68-word vocabulary + tokenizer
├── data.py       # synthetic corpus + batch creation
├── model.py      # attention, feed-forward, transformer block, TinyLLM
├── train.py      # the training loop
├── checkpoint.py # save/load trained weights
├── cli.py        # command-line entry point + demo output
└── __main__.py   # enables `python -m toy_llm`
tests/            # pytest unit + behavioural tests
```

## Prerequisites

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/) for dependency management (recommended)

Dependencies (installed automatically, see [pyproject.toml](pyproject.toml)):

- `torch`
- `numpy`

A GPU is **not** required — the model trains in seconds on a CPU. If a CUDA device is available, it will be used automatically.

## Installation

Clone the repository and install dependencies with uv:

```bash
git clone https://github.com/scottbeaudreau/toy-llm
cd toy-llm
uv sync
```

## Running It

First train the model once and save the weights to a checkpoint:

```bash
uv run toy-llm --train
```

This writes `toy-llm.pt`. After that, every run **loads** those saved weights —
no retraining — and inspects a prompt in an instant:

```bash
uv run toy-llm "SEE SPOT"
```

You can pass a sampling temperature, run the fuller multi-prompt demo, point at a
custom checkpoint path, or invoke the package as a module:

```bash
uv run toy-llm "THE DOG CAN" 0.8
uv run toy-llm --demo
uv run toy-llm --train --checkpoint my-model.pt
uv run toy-llm --checkpoint my-model.pt "YOU WILL FIND"
uv run python -m toy_llm "YOU WILL FIND"
```

`--train` always retrains from scratch and overwrites the checkpoint; running
without it requires a checkpoint to already exist.

Training prints the loss every 100 steps, followed by output like:

```
Prompt: "SEE PUFF ..."
Top next-token probabilities:
       JUMP  72.10%
        RUN  11.30%
       PLAY   8.45%
       ...

Greedy completion:
  SEE SPOT RUN
```

## Using It as a Library

Every piece is importable, so you can train and probe the model from your own
scripts or a notebook:

```python
from toy_llm import Config, TinyLLM
from toy_llm.train import train_model

model = train_model(Config(max_iters=400), verbose=False)

print(model.generate("YOU WILL FIND", max_new_tokens=1, sample=False))
print(model.next_token_probs("SEE SPOT", top_k=5))
```

Weights persist to a single self-describing file (it stores the config and
vocabulary alongside the weights, so loading rebuilds the exact model):

```python
from toy_llm import save_checkpoint, load_checkpoint

save_checkpoint(model, "toy-llm.pt")
model = load_checkpoint("toy-llm.pt")  # returns a ready-to-use model in eval mode
```

## Tests

The test suite covers the tokenizer, data pipeline, model shapes, the causal
mask, generation, and that training actually drives the loss down. Run it with:

```bash
uv sync --extra dev
uv run pytest
```

## Customizing

The model is tuned entirely through the [`Config`](toy_llm/config.py) dataclass — adjust the embedding width, number of transformer blocks, context length, training iterations, or learning rate and re-run.

To extend the vocabulary or training data, edit [`VOCAB_WORDS`](toy_llm/vocab.py) and [`CORPUS_LINES`](toy_llm/data.py). Every word used in the corpus must exist in the vocabulary, and `vocab_size` in `Config` must match the vocabulary length (`TinyLLM` checks this for you at construction time).

## License

[MIT](LICENSE)
