"""
Score 100 nt junction-centered windows with chimGrinder.

Missing default weights are downloaded from GitHub Releases automatically.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.chimgrinder import (
    ChimGrinder,
    count_parameters,
    encode_junction_window,
    load_chimgrinder,
)
import torch


def main() -> None:
    print("=" * 60)
    print("chimGrinder junction-window scoring (CRATe filter)")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    bare = ChimGrinder().to(device)
    stats = count_parameters(bare)
    print(f"architecture parameters: {stats['total']:,} (~{stats['total_millions']:.1f}M)")

    print("loading fine-tuned weights (auto-download if missing)...")
    model = load_chimgrinder(device=device)

    examples = [
        ("polyA-polyT synthetic window", "A" * 50 + "T" * 50),
        ("GC-balanced toy window", ("ACGT" * 12 + "AC") + ("TGCA" * 12 + "TG")),
    ]

    print("\nPredictions (P(class=authentic junction)):")
    for name, seq in examples:
        assert len(seq) == 100, (name, len(seq))
        tokens = encode_junction_window(seq).to(device)
        score = float(model.predict_proba(tokens))
        print(f"  {name}: {score:.4f}")


if __name__ == "__main__":
    main()
