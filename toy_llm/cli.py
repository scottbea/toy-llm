"""Command-line entry point and human-readable demo output."""

import argparse
import random
import time

from toy_llm.checkpoint import (
    DEFAULT_CHECKPOINT_PATH,
    load_checkpoint,
    save_checkpoint,
)
from toy_llm.model import TinyLLM
from toy_llm.train import resolve_device, train_model


def print_probs(model: TinyLLM, prompt: str, top_k: int = 10) -> None:
    print(f'Prompt: "{prompt} ..."')
    print("Top next-token probabilities:")

    for word, prob in model.next_token_probs(prompt, top_k=top_k):
        print(f"  {word:>8s}  {prob:6.2%}")

    print()


def print_attention(model: TinyLLM, prompt: str) -> None:
    words, weights = model.first_block_attention_matrix(prompt)

    print(f'First-block causal attention for: "{prompt}"')
    print()

    header = "          " + " ".join(f"{w:>8s}" for w in words)
    print(header)

    for i, row_word in enumerate(words):
        row = " ".join(f"{float(weights[i, j]):8.2f}" for j in range(len(words)))
        print(f"{row_word:>8s}  {row}")

    print()


def demo(model: TinyLLM) -> None:
    """Show a fuller tour: probabilities, completions, and attention."""
    print_probs(model, "SEE PUFF", top_k=10)
    print_probs(model, "YOU WILL FIND", top_k=10)
    print_probs(model, "THE DOG CAN", top_k=10)

    print("Greedy completions:")
    print(" ", model.generate("SEE SPOT", max_new_tokens=5, sample=False))
    print(" ", model.generate("YOU WILL FIND", max_new_tokens=5, sample=False))
    print(" ", model.generate("THE DOG CAN", max_new_tokens=5, sample=False))
    print()

    print("Sampled completions:")
    print(" ", model.generate("SEE SPOT", max_new_tokens=5, temperature=0.8, sample=True))
    print(" ", model.generate("YOU WILL FIND", max_new_tokens=5, temperature=0.8, sample=True))
    print(" ", model.generate("THE DOG CAN", max_new_tokens=5, temperature=0.8, sample=True))
    print()

    print_attention(model, "SEE SPOT")
    print_attention(model, "YOU WILL FIND")
    print_attention(model, "THE DOG CAN")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="toy-llm",
        description="Train a tiny from-scratch LLM and inspect its predictions.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="SEE SPOT",
        help='Prompt to inspect (default: "SEE SPOT").',
    )
    parser.add_argument(
        "temperature",
        nargs="?",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the fuller demo across several prompts instead.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train from scratch and save the weights to the checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT_PATH,
        metavar="PATH",
        help=f"Checkpoint path to load from or save to (default: {DEFAULT_CHECKPOINT_PATH}).",
    )
    parser.add_argument(
        "--words",
        action="store_true",
        help="List the model's vocabulary words and exit.",
    )
    args = parser.parse_args(argv)

    # Fresh randomness per run so sampled output varies.
    random.seed(time.time())

    if args.train:
        model = train_model()
        saved_to = save_checkpoint(model, args.checkpoint)
        print(f"Saved checkpoint to {saved_to}")
        print()
    else:
        try:
            model = load_checkpoint(args.checkpoint, device=resolve_device())
        except FileNotFoundError:
            parser.error(
                f"No checkpoint at {args.checkpoint!r}. "
                f"Train and save one first with: toy-llm --train"
            )

    if args.demo:
        demo(model)
        return

    if args.words:
        print("Model vocabulary:")
        for i, word in enumerate(model.vocab):
            print(f"  {i:>2d}: {word}")
        return

    prompt = args.prompt.upper()

    print_probs(model, prompt, top_k=10)

    print("Greedy completion:")
    print(f' Prompt: "{prompt} ..." | temperature: {args.temperature}')
    print(" ", model.generate(prompt, max_new_tokens=1, temperature=args.temperature, sample=False))
    print()

    print_attention(model, prompt)


if __name__ == "__main__":
    main()
