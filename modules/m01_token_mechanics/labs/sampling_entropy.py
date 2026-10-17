"""Lab 2: how temperature, top_p, top_k and penalties reshape a next-token distribution.

Usage:
    python labs/sampling_entropy.py
    python labs/sampling_entropy.py --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m01_token_mechanics.sampling import (  # noqa: E402
    DecodingConfig,
    ToyBigramModel,
    decode_distribution,
    softmax,
    sweep,
)

# Next-token logits after the prompt "The capital of France is".
VOCAB = [" Paris", " a", " the", " located", " known", " Lyon", " not", " one", " beautiful", " France"]
LOGITS = [9.0, 6.5, 6.0, 5.5, 5.0, 4.0, 3.5, 3.0, 2.5, 1.0]


def show_distribution() -> None:
    print("Step 1 - raw softmax (T=1.0):")
    for tok, p in zip(VOCAB, softmax(LOGITS, 1.0), strict=True):
        print(f"  {tok!r:<13} {p:7.4f} {'#' * round(p * 50)}")


def show_sweep() -> None:
    print("\nStep 2 - temperature x top_p sweep (entropy in bits, after the top_p cut):")
    print(f"  {'T':>4} {'top_p':>6} {'H(bits)':>8} {'nucleus':>8} {'p(top)':>7}")
    for row in sweep(LOGITS, [0.0, 0.3, 0.7, 1.0, 1.5, 2.0], [1.0, 0.95, 0.9, 0.5]):
        print(f"  {row.temperature:>4.1f} {row.top_p:>6.2f} {row.entropy_bits:>8.3f}"
              f" {row.nucleus_size:>8d} {row.top_prob:>7.3f}")


def show_penalties() -> None:
    print("\nStep 3 - frequency/presence penalties (token ' Paris' already used 3 times):")
    counts = {0: 3}
    for fp, pp in [(0.0, 0.0), (0.0, 1.0), (0.5, 0.0), (1.0, 1.0)]:
        stats = decode_distribution(LOGITS, DecodingConfig(frequency_penalty=fp, presence_penalty=pp), counts)
        print(f"  freq={fp:.1f} pres={pp:.1f}  p(' Paris')={stats.probs[0]:.4f}"
              f"  top={VOCAB[stats.top_token]!r}  H={stats.entropy_bits:.3f} bits")


def show_generation(seed: int) -> None:
    print(f"\nStep 4 - autoregressive loop on a toy bigram model (seed={seed}):")
    vocab = ["the", "cat", "sat", "on", "mat", "and", "dog", "ran", ".", "</s>"]
    table = {
        "<s>": {"the": 5.0, "dog": 2.0},
        "the": {"cat": 4.0, "mat": 3.0, "dog": 3.0},
        "cat": {"sat": 4.0, "ran": 2.0, "and": 1.5},
        "dog": {"ran": 4.0, "sat": 2.0, "and": 1.5},
        "sat": {"on": 5.0, ".": 1.0},
        "ran": {"on": 3.0, ".": 2.5, "and": 2.0},
        "on": {"the": 5.0},
        "mat": {".": 4.0, "and": 2.5},
        "and": {"the": 4.0, "sat": 1.0},
        ".": {"</s>": 3.0, "the": 2.0},
    }
    model = ToyBigramModel(vocab, table)
    configs = {
        "greedy (T=0)": DecodingConfig(temperature=0.0),
        "T=0.7, top_p=0.9": DecodingConfig(temperature=0.7, top_p=0.9),
        "T=1.5": DecodingConfig(temperature=1.5),
        "greedy + freq 1.5": DecodingConfig(temperature=0.0, frequency_penalty=1.5),
    }
    for name, cfg in configs.items():
        words = model.generate([], cfg, max_new_tokens=16, seed=seed)
        print(f"  {name:<18} -> {' '.join(words)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    show_distribution()
    show_sweep()
    show_penalties()
    show_generation(args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
