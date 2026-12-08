# AGENTS.md

Instructions for coding agents (OpenCode, Cursor, Claude Code, etc.) working on this repository.

## Project Goal
Mature research harness that externalizes residual-stream / continuous-latent representations into inspectable residual vector quantization (RVQ) codebooks. Target uses: red-teaming latent interventions, mechanistic interpretability experiments, and agent-to-agent high-bandwidth communication.

## Key Files
- `model.py` — Core architecture (`IdeaEncoder`, `IdeaRVQ`, `IdeaCodebook`). The original TODOs and the quantization-init fix are documented in the header.
- `neuralese/cli.py` — CLI harness: `encode`, `inspect`, `reconstruct`, `fidelity`, `checkpoint`, `info`.
- `neuralese/runtime.py` — Config, tokenizer handling, deterministic dummy model, checkpoint I/O, RVQ encode/decode and metrics.
- `tests/` — `test_quantizer.py` (mask/decode/init/dead-code reset) and `test_cli.py` (end-to-end).
- `examples/` — Runnable encode → inspect → reconstruct scripts.
- `train.py` / `dataloader.py` — Experimental training path; the text decoder is not implemented.

## Current State (v0.2.0)
- CLI drives the real `IdeaEncoder → IdeaRVQ` path. No checkpoint means a deterministic, calibrated, **untrained** dummy model.
- `--checkpoint` loads the repository checkpoint format, including config and tokenizer source.
- `reconstruct` and `fidelity` are **latent-space only**. There is no text decoder.
- Quantization initialization, the encoder/quantizer mask semantics, empty-batch EMA, and dead-code reset are fixed. Query injection and full attention-mask materialization remain open.
- `pip install -e .` installs the `neuralese` console script. Training deps live in `.[train]`.

## Immediate Polish Tasks
1. Train and ship a decoder, then add text-reconstruction fidelity.
2. Add a real release checkpoint or a reproducible training recipe that produces one.
3. Expand tests for checkpoint config inference and malformed code inputs.
4. Add benchmark numbers from actual training runs to the README (only after they exist).
5. Improve query-injection ergonomics and reduce full attention-mask materialization.

## Style
- Keep research code readable and heavily commented.
- Prefer explicit over clever.
- Document any new assumptions about latent bandwidth or codebook semantics.
- Keep CLI output honest: label dummy / untrained / latent-only results.

## Do Not
- Claim production readiness or that frontier models already use this exact scheme.
- Describe latent reconstruction as recovered text.
- Remove the original experimental notes; they are valuable context.
- Add a fake benchmark number or a fake trained checkpoint.
