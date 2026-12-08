# Experimental / legacy training path

This directory holds the original end-to-end training attempt. It is kept for
context, not as a supported workflow.

Why it is not wired up:

- `legacy_train.py` targets an older `IdeaCodebook(d_model, ...)` constructor.
  The current `model.py` takes `LlamaConfig`-style encoder/quantizer/decoder
  configs.
- It imports a text decoder that is **not implemented** in this repository.
- It calls `make_squad_dataloader`, which does not exist. The working streaming
  loader is `dataloader.py` at the repository root.

The current `dataloader.py` (SlimPajama streaming) and `optimizer.py` at the
repository root are usable pieces, but there is no supported training command.

What this means for the demo:

- The CLI builds a deterministic, **untrained** `IdeaEncoder -> IdeaRVQ` model.
- Its codebook is data-calibrated, so codes vary with the input, but the codes
  carry no learned semantics.
- `neuralese fidelity` measures latent-space reconstruction, not text recovery.

To make the training path real, the missing piece is a decoder plus a training
loop matched to the current config-based `IdeaCodebook`. That is tracked in the
repository's immediate polish tasks.

Run the legacy file only to read it; it exits with an explanation:

```bash
python experimental/legacy_train.py
```
