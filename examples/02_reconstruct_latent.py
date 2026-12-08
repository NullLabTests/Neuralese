#!/usr/bin/env python3
"""
Example 2: encode -> decode -> latent reconstruction fidelity.

This is a *latent-space* reconstruction: RVQ indices are decoded back into the
continuous encoder space. No text decoder is shipped with this repository.

Run from the repository root:
    python examples/02_reconstruct_latent.py
    python examples/02_reconstruct_latent.py --checkpoint /tmp/neuralese_demo.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Allow running this file directly from a source checkout, before installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralese.runtime import (
    codebook_usage,
    decode_codes,
    encode_text,
    load_or_build,
    reconstruction_metrics,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint.")
    parser.add_argument("--text", default="Latent codes can be decoded back into a continuous vector.")
    parser.add_argument("--tokenizer", default="bytes", help="'bytes' or a tokenizer directory.")
    parser.add_argument(
        "--output",
        default="examples/out_latent.pt",
        help="Where to save the reconstructed latent (.pt, .npy, or .json).",
    )
    args = parser.parse_args()

    model, config, tokenizer_info, meta = load_or_build(
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device="cpu",
    )
    result = encode_text(model, config, tokenizer_info, args.text, device="cpu")
    reconstructed = decode_codes(model, result.codes[0])  # (1, steps, hidden)

    metrics = reconstruction_metrics(result.compressed, reconstructed, result.valid_mask)
    usage = codebook_usage(result.codes[0], config.codebook_size)

    print(f"Model source: {meta.get('source')}")
    print(f"Codes: {result.codes.shape[1]} steps x {result.codes.shape[2]} levels")
    print(f"Reconstructed latent: {tuple(reconstructed.shape[1:])}")
    print("Latent fidelity:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print("Codebook usage:")
    for row in usage:
        print(
            f"  level {row['level']}: {row['unique_codes']}/{row['codebook_size']} unique, "
            f"perplexity={row['perplexity']:.2f}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "codes": result.codes[0],
            "latent": reconstructed[0],
            "metrics": metrics,
            "config": config.to_dict(),
        },
        output,
    )
    print(f"\nSaved reconstructed latent -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
