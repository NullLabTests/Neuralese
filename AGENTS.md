# AGENTS.md

Instructions for coding agents (OpenCode, Cursor, Claude Code, etc.) working on this repository.

## Project Goal
Mature research harness that externalizes residual-stream / continuous-latent representations into inspectable residual vector quantization (RVQ) codebooks. Target uses: red-teaming latent interventions, mechanistic interpretability experiments, and agent-to-agent high-bandwidth communication.

## Key Files
- `model.py` — Core architecture (`IdeaEncoder`, `IdeaRVQ`, `IdeaCodebook`). The original TODOs and the quantization-init fix are documented in the header.
- `neuralese/cli.py` — CLI harness: `encode`, `inspect`, `reconstruct`, `fidelity`, `checkpoint`, `info`, `schema`, `call`, `skill`.
- `neuralese/runtime.py` — Config, tokenizer handling, deterministic dummy model, checkpoint I/O, RVQ encode/decode and metrics.
- `neuralese/tool.py` — Stable tool surface: JSON schemas and `NeuraleseTool.call(...)`.
- `neuralese/mcp_server.py` — Dependency-free MCP stdio server.
- `tests/` — `test_quantizer.py`, `test_cli.py`, `test_tool.py`.
- `examples/` — Encode → inspect → reconstruct, tool API, and MCP stdio examples.
- `dataloader.py` / `optimizer.py` — Retained streaming-data and training pieces.
- `experimental/legacy_train.py` — Historical training snapshot; intentionally exits with an explanation.

## Current State (v0.2.1)
- CLI drives the real `IdeaEncoder → IdeaRVQ` path. No checkpoint means a deterministic, calibrated, **untrained** dummy model.
- The demo uses a stabilized query-attention init and a longer calibration corpus so codes vary visibly instead of collapsing to `0`. This is initialization, not training.
- `--checkpoint` loads the repository checkpoint format, including config and tokenizer source.
- `reconstruct` and `fidelity` are **latent-space only**. There is no text decoder.
- The same five operations are exposed through Python (`neuralese.tool`), JSON CLI (`schema`/`call`), and MCP (`python -m neuralese.mcp_server`). Every response carries `schema_version: "neuralese.tool.v1"`.
- `neuralese skill --copy-to DIR` installs the agent skill manifest.
- Quantization initialization, the encoder/quantizer mask semantics, empty-batch EMA, and dead-code reset are fixed. Query injection and full attention-mask materialization remain open.
- `pip install -e .` installs the `neuralese` console script. Training deps live in `.[train]`, but no training command is supported yet.

## Immediate Polish Tasks
1. Train and ship a decoder, then add text-reconstruction fidelity.
2. Replace the quarantined legacy trainer with a config-matched training loop and a reproducible checkpoint recipe.
3. Expand tests for checkpoint config inference and malformed code inputs.
4. Add benchmark numbers from actual training runs to the README (only after they exist).
5. Improve query-injection ergonomics and reduce full attention-mask materialization.
6. Add a recorded terminal demo (GIF/asciinema) and a 1280×640 social preview.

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
