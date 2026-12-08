# Notes on this revision

## v0.2.0 — real RVQ CLI and correctness pass (December 2026)

- Replaced the hash-based CLI demo encoder with the real `IdeaEncoder → IdeaRVQ`
  path. `encode`, `inspect`, `reconstruct`, `fidelity`, `checkpoint`, and `info`
  now operate on actual codebook indices and latents.
- Added `neuralese/runtime.py`: serializable config, tokenizer handling,
  deterministic calibrated dummy model, checkpoint save/load, encode/decode,
  inspection, and latent-fidelity metrics.
- Fixed a mask-semantics bug where `IdeaRVQ` interpreted the encoder's valid-query
  mask as a padding mask, producing `-1` for every query step.
- Fixed quantization initialization: codebooks now initialize at the scale of
  RMS-normalized encoder activations, with data-aware initialization, empty-batch
  EMA guards, and a working unused-code reset.
- Added Transformers 5.x compatibility for RoPE theta and attention dropout.
- Added `tests/` (quantizer path + end-to-end CLI) and `examples/` (encode →
  inspect → reconstruct).
- Added `--checkpoint`, `--config`, `--tokenizer`, `--device`, `--json`, logging,
  and clear error handling to the CLI.
- Updated packaging: `pip install -e .` installs the `neuralese` console script;
  training-only dependencies moved to the `train` extra.
- Updated README with real commands, current 2026 context, limitations, and the
  governance / next-issues framing.

**Still incomplete:** text decoder, trained release checkpoint, and the original
end-to-end training loop. `reconstruct` is latent-space only.

## Previous packaging revision

- Corrected spelling from "Nueralese" → "Neuralese" in documentation.
- Added comprehensive README explaining the connection to the December 2026 neuralese discourse.
- Added requirements.txt.
- Original source files left largely intact so the experimental code remains as the author wrote it.
- Known issues from the original model.py header are documented in the README.

Original: https://github.com/samlayton99/Nueralese
