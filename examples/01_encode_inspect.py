#!/usr/bin/env python3
"""
Example 1: encode -> inspect.

Builds the deterministic dummy model, runs the real IdeaEncoder -> IdeaRVQ path,
and prints the codes plus nearest-code diagnostics.

Run from the repository root:
    python examples/01_encode_inspect.py
    python examples/01_encode_inspect.py --checkpoint /tmp/neuralese_demo.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this file directly from a source checkout, before installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralese.runtime import (
    encode_text,
    format_table,
    inspect_codes,
    load_or_build,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint.")
    parser.add_argument("--text", default="The model reasons by passing residual vectors.")
    parser.add_argument("--tokenizer", default="bytes", help="'bytes' or a tokenizer directory.")
    args = parser.parse_args()

    model, config, tokenizer_info, meta = load_or_build(
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device="cpu",
    )
    result = encode_text(model, config, tokenizer_info, args.text, device="cpu")

    print(f"Model source: {meta.get('source')}")
    print(f"Latent shape: {tuple(result.compressed.shape)} | code shape: {tuple(result.codes.shape)}")
    print("\nCodes (one row per query step, one column per RVQ level):")
    for step, row in enumerate(result.codes[0].tolist()):
        print(f"  step {step:02d}: " + ", ".join(f"{code:4d}" for code in row))

    inspection = inspect_codes(model, result.codes[0])
    rows = []
    for row in inspection["rows"]:
        rows.append(
            {
                "step": row["step"],
                "level": row["level"],
                "code": row["code"],
                "norm": "-" if row.get("padding") else f"{row['vector_norm']:.3f}",
                "nearest": "-"
                if row.get("padding")
                else f"{row['nearest_other_distance']:.3f}",
            }
        )
    print("\nNearest-code diagnostics:")
    print(format_table(rows, ["step", "level", "code", "norm", "nearest"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
