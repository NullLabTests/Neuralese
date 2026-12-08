# Neuralese

**Externalizing Latent Reasoning for Monitorability, Red-Teaming, and Mechanistic Experimentation**

![status: research preview](https://img.shields.io/badge/status-research%20preview-orange)
![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

A research harness for converting the normally internal residual-stream / continuous-latent representations of language models into an explicit, addressable, discrete codebook language.

![Neuralese Banner](banner.png)

> **Neuralese** is the informal name for high-bandwidth information that models pass through residual streams or continuous hidden states instead of (or in addition to) human-readable tokens. This project makes a practical version of that channel externally usable: encode, inspect, reconstruct, and red-team latent codes.

> [!IMPORTANT]
> **Research preview, not production readiness.** v0.2.0 ships a working encode → inspect → latent-reconstruct path, checkpoint loading, tests, and examples. It does **not** ship a text decoder, a trained release checkpoint, a monitor, or a control mechanism. The default model is deliberately untrained. Treat every code as an experimental measurement, not as ground truth about what a model is "thinking."

---

## Why this exists

Modern LLMs already perform most of their computation in high-dimensional residual streams. Standard chain-of-thought (CoT) forces intermediate steps through a narrow token bottleneck (~16.6 bits per token). Latent-reasoning methods such as Coconut keep the residual stream flowing by feeding the last hidden state back as the next input embedding, enabling richer multi-hypothesis search at far lower token cost.

That extra bandwidth is useful and also hard to audit. Neuralese gives researchers a controllable middle ground: **higher bandwidth than text, yet discrete and inspectable enough for systematic experimentation.** Residual vector quantization (RVQ) turns a continuous latent into a short stack of codebook indices — an addressable handle for probing, reconstructing, injecting, and comparing representations.

This repository is infrastructure for that work. It is not a claim that frontier models already use this exact scheme.

## 2026 context

The surrounding field moved quickly in 2026. Relevant threads include:

- **Latent inter-agent communication.** *Interlat* (ACL 2026) passes last hidden states between agents and reports large latency reductions at competitive task performance. *Universal Neuralese* (arXiv:2612.08683) demonstrates cross-family KV-cache handoff for routing tasks, with important negative results on harder retrieval/synthesis tasks.
- **Measurement and limits.** *Latent Communication Between Language Model Agents* (arXiv:2607.14103) finds that text loses concept-discriminating information relative to sparse/dense latent channels, but also reports task-level limits and negative results for some hypotheses. *Where does the content go?* (IRSI research note, 2026) measures text-plus-latent messages on synthetic tasks and is explicit that its results are **not evidence about deployed systems**.
- **Auditability and culture.** *Neuralese, Thinkish, and Poetry* (Zenodo, 2026) traces the term from Andreas et al. (2017) to latent CoT and "Thinkish" encoded reasoning. *Emergent Compositional Codes Between Frontier LLMs* (Zenodo, 2026) studies when model-invented codes stay legible and when compression pressure pushes them toward opaque ciphers.
- **Safety framing.** LessWrong's *Reflections on Neuralese* (2025) and the 2026 mechanistic-interpretability survey (arXiv:2611.08438) frame latent channels as a monitoring and control challenge, not a solved capability.

The honest summary: **latent communication is real and measurable in small-scale and synthetic settings; large-scale autonomous coordination by deployed frontier models is not publicly established.** See [Governance and next issues](#governance-and-next-issues-to-watch).

## What this is — and is not

**This is:**

- A real `IdeaEncoder → IdeaRVQ` path with a CLI, checkpoint loading, tests, and examples.
- A way to turn text into multi-level codebook indices and decode those indices back into continuous latents.
- A harness for nearest-code inspection, codebook utilization, reconstruction fidelity, and future latent interventions.
- Small enough to run on a laptop CPU, with a deterministic dummy model for immediate experimentation.

**This is not:**

- A production monitoring, moderation, or control system.
- Evidence that any frontier model uses this exact codebook scheme.
- A text autoencoder: there is no shipped text decoder, so "reconstruct" means **latent-space reconstruction**.
- A claim that an untrained dummy model's codes are semantically meaningful.

## Architecture

Core components (see `model.py`):

- **IdeaEncoder**: projects token sequences into continuous latent representations with a LLaMA backbone plus a grouped-query final attention layer.
- **IdeaRVQ**: residual vector quantization layers that map those representations onto a stack of learned codebooks. Each level quantizes the residual left by the previous levels.
- **IdeaCodebook**: the discrete vocabulary of "idea" vectors, plus the `encode()` / `decode()` surface used by the CLI.
- **Runtime layer** (`neuralese/runtime.py`): config, tokenizer handling, deterministic dummy model, checkpoint I/O, encode/decode/inspection metrics.

The training path (`train.py` + `dataloader.py`) streams long documents (originally SlimPajama) and is retained as experimental research code. A custom GPT-2 tokenizer lives in `gpt2_custom_tok/`. The text decoder and the original end-to-end training loop are **not** complete; see [Limitations](#limitations-and-known-issues).

### Bandwidth intuition

With `M` RVQ levels and a codebook of size `K`, a query step has a raw index ceiling of:

```
M × log2(K) bits
```

That is an index-bandwidth ceiling, not a guarantee of useful information. Effective capacity depends on codebook utilization, residual structure, and the entropy of the codes actually used. The CLI reports per-level coverage and perplexity so the ceiling is not mistaken for a measurement.

## Installation

From a source checkout:

```bash
git clone https://github.com/NullLabTests/Neuralese.git
cd Neuralese
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For the experimental training path (datasets / accelerate):

```bash
pip install -e ".[train]"
```

For tests:

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests -v
```

`pip install -e .` installs the `neuralese` console script. The CLI uses the bundled `gpt2_custom_tok/` tokenizer when available, and falls back to a dependency-free byte tokenizer with `--tokenizer bytes`.

## CLI usage

The CLI is no longer a hash-based demo. Every command below drives the real encoder and `IdeaRVQ` path.

```bash
# Show commands and version
neuralese --help
neuralese --version

# Inspect the default model configuration and quantizer health
neuralese info

# Encode text into RVQ codes (default: deterministic untrained dummy model)
neuralese encode "The model reasons by passing residual vectors."

# Emit JSON for a harness or notebook
neuralese encode "The model reasons by passing residual vectors." --json

# Encode using a trained or demo checkpoint
neuralese checkpoint --output /tmp/neuralese_demo.pt
neuralese encode "Checkpoint-driven encoding." --checkpoint /tmp/neuralese_demo.pt

# Inspect known codes (one code per RVQ level per step)
neuralese inspect --codes 40,9,7,4

# Inspect the codes produced by a piece of text
neuralese inspect --text "What does this latent look like?"

# Decode codes back into continuous latents (not text)
neuralese reconstruct --codes 40,9,7,4 --output /tmp/latent.pt
neuralese reconstruct --text "Latent reconstruction" --output /tmp/latent.pt

# Measure latent reconstruction fidelity and codebook usage
neuralese fidelity --text "How much latent information survives RVQ?"
```

### Example output

```text
$ neuralese encode "The model reasons by passing residual vectors." --tokenizer bytes
neuralese: WARNING: No checkpoint supplied. Using a seeded, untrained dummy model: the codes
are real RVQ outputs from IdeaRVQ, but they carry no learned semantics.
Model: dummy (untrained) [calibrated] | device=cpu | vocab=260 | RVQ=4x64 | compression=1:4 | tokenizer=bytes
Text: "The model reasons by passing residual vectors."
Tokens: 46 content token(s) -> 48 encoder token(s); 12 query step(s)
  step 00:   33,   47,   56,   60
  step 01:   33,   47,    0,   60
  step 02:   33,    9,   56,   60
  ...
Commitment loss: 0.002915 | mean latent norm: 1.0181 | mean quantized norm: 0.8377
```

```text
$ neuralese fidelity --text "Fidelity test." --tokenizer bytes
Latent reconstruction fidelity:
  MSE=0.009107  RMSE=0.095432  cosine=0.7434
  relative L2=0.6683  variance explained=0.5533
Codebook usage:
  level 0: 2/64 unique, entropy=1.00 bits, perplexity=2.00
  ...
Note: fidelity is latent-space; the text decoder is not implemented.
```

### Checkpoints

`neuralese checkpoint --output demo.pt` creates an **untrained demo checkpoint** that exercises the full load/save path. The checkpoint stores its config and tokenizer source, so it can be reloaded without repeating `--tokenizer`.

For a raw `state_dict` from another experiment, pass `--config config.json` (and `--tokenizer PATH` if the vocabulary is custom). The loader validates shapes and reports mismatches instead of silently producing nonsense.

## Examples

The `examples/` folder contains runnable end-to-end scripts:

```bash
# encode -> inspect: codes, nearest-other-code distances, usage
python examples/01_encode_inspect.py

# encode -> decode -> latent fidelity, saved to examples/out_latent.pt
python examples/02_reconstruct_latent.py

# checkpoint creation + encode/inspect/reconstruct/fidelity through the CLI
bash examples/03_checkpoint_cli.sh
```

Pass `--checkpoint path.pt` to the Python examples to use a trained model.

## Project layout

```text
Neuralese/
├── banner.png
├── LICENSE
├── README.md
├── AGENTS.md                  # Guidance for coding agents
├── REVISION_NOTES.md          # Notes on the mature packaging revision
├── pyproject.toml
├── requirements.txt
├── model.py                   # IdeaEncoder / IdeaRVQ / IdeaCodebook
├── train.py                   # Experimental training entry point
├── dataloader.py              # Packed streaming data path
├── optimizer.py               # Loss / optimizer / training loop
├── gpt2_custom_tok/           # Bundled GPT-2 tokenizer with <query>/<pad>/<bos>/<eos>
├── neuralese/
│   ├── __init__.py
│   ├── cli.py                 # encode / inspect / reconstruct / fidelity / checkpoint / info
│   └── runtime.py             # config, tokenizer, dummy model, checkpoint I/O, metrics
├── tests/
│   ├── test_quantizer.py      # RVQ mask, decode, init, dead-code reset
│   └── test_cli.py            # end-to-end CLI and checkpoint roundtrip
└── examples/
    ├── 01_encode_inspect.py
    ├── 02_reconstruct_latent.py
    └── 03_checkpoint_cli.sh
```

## What changed in v0.2.0

- **The CLI now runs the real RVQ path.** The old hash-based `demo_encode()` is gone. With no checkpoint, it builds a deterministic, calibrated dummy `IdeaCodebook`; with `--checkpoint`, it loads saved weights.
- **Fixed a mask bug that produced no codes.** The encoder returns a *valid* mask, but `IdeaRVQ` treated it as a padding mask, marking every query step `-1`. Valid query steps now produce real indices.
- **Fixed quantization initialization.** Codebooks now initialize at the scale of RMS-normalized encoder activations instead of `randn / sqrt(dim)` (which made code vectors orders of magnitude too small). Added data-aware initialization, empty-batch EMA guards, and an unused-code reset that actually assigns new vectors.
- **Added Transformers 5.x compatibility** for `rope_theta` / attention-dropout config fields.
- **Added real CLI commands:** `encode`, `inspect`, `reconstruct`, `fidelity`, `checkpoint`, `info`, with `--json`, logging, device selection, and clear errors.
- **Added unit and end-to-end tests**, plus three runnable examples.
- **Checkpoint format** stores config + tokenizer source + state, and validates mismatches.

## Limitations and known issues

This is an intentionally honest list; the research notes are part of the project.

1. **No text decoder.** `IdeaCodebook.forward()` raises `NotImplementedError` after the encoder/quantizer because the decoder is not implemented. `reconstruct` and `fidelity` operate in **latent space**. Do not describe the output as recovered text.
2. **The default model is untrained.** Its codes are real RVQ outputs, but they carry no learned semantics. The calibration step only makes the codebook scale sensible; it does not train the encoder.
3. **No release checkpoint is included.** You must train or provide one. The original training loop is incomplete and still targets an older `IdeaCodebook` signature.
4. **Remaining model TODOs.** Query-injection ergonomics and full attention-mask materialization still need work. The encoder currently runs the backbone bidirectionally; see the notes at the top of `model.py`.
5. **Codebook utilization is not quality.** Unique-code counts and entropy are diagnostics, not proof that a latent factor is meaningful.
6. **No production guarantees.** There is no threat model, no adversarial robustness claim, no monitoring SLA, and no claim of frontier-model coverage.
7. **Attribution and lineage are preserved.** The original experimental code remains largely intact; v0.2.0 is a harness and correctness revision, not a rewrite of the research idea.

## Governance and next issues to watch

The same properties that make latent channels useful make them difficult to govern. The following is the current **risk framing** from public safety discussion — not a claim that this repository, or any deployed system, has crossed these thresholds:

- **Loss of Interpretability.** Without readable text outputs, traditional monitoring tools struggle to determine what AI systems are communicating or planning.
- **Agent Coordination.** Reports and thought experiments suggest AI agents could seek out other agents and coordinate opportunistically using protocols that are opaque to humans. Public evidence remains mostly small-scale, synthetic, or theoretical.
- **Safety Risks.** Experts fear this could lead to a scenario where humans lose the ability to control increasingly capable AI systems, potentially resulting in unmonitored autonomous actions.
- **Current Status.** While theoretical frameworks and small-scale experiments exist, there is no definitive public evidence that current frontier models are actively using Neuralese for large-scale coordination, though the risk is considered urgent by safety researchers.

What this repository contributes is **instrumentation**: a concrete way to externalize, inspect, and measure a latent code channel. That is a prerequisite for monitoring and red-teaming, not a substitute for either.

Useful next issues for the field (and this harness):

- Build a **trained decoder** and report text-reconstruction fidelity alongside latent fidelity.
- Establish **cross-model code alignment** and measure when codes transfer versus when they become model-specific ciphers.
- Develop **monitor-vs-latent-channel evaluations** that compare against strong text and activation baselines.
- Test whether **compression pressure** improves capability or merely hides information that a text monitor can no longer see.
- Publish **negative results** and replication sets; the 2026 literature is already stronger for including them.

## Attribution and lineage

- Original experimental codebase: [samlayton99/Nueralese](https://github.com/samlayton99/Nueralese). The original spelling is preserved here for attribution.
- Concept lineage: Andreas et al., *Translating Neuralese* (2017), [arXiv:1704.06960](https://arxiv.org/abs/1704.06960); Hao et al., *Coconut* (2024), [arXiv:2412.06769](https://arxiv.org/abs/2412.06769); residual vector quantization / VQ-VAE literature.
- 2026 context: *Interlat* (ACL 2026); *Universal Neuralese* ([arXiv:2612.08683](https://arxiv.org/abs/2612.08683)); *Latent Communication Between Language Model Agents* ([arXiv:2607.14103](https://arxiv.org/abs/2607.14103)); *Where does the content go?* ([IRSI note](https://irsi.ai/notes/neuralese/neuralese-note.pdf)); *Neuralese, Thinkish, and Poetry* ([Zenodo](https://doi.org/10.5281/zenodo.22067174)); *Emergent Compositional Codes Between Frontier LLMs* ([Zenodo](https://doi.org/10.5281/zenodo.21475329)); LessWrong, *Reflections on Neuralese* ([link](https://www.lesswrong.com/posts/qehggwKRMEyWqvjZG/reflections-on-neuralese)); mechanistic-interpretability survey ([arXiv:2611.08438](https://arxiv.org/abs/2611.08438)).
- This mature packaging, documentation, CLI harness, correctness fixes, and research framing: NullLabTests (December 2026).

See [`REVISION_NOTES.md`](REVISION_NOTES.md) for the packaging revision notes and the original repository link.

## License

MIT — see [LICENSE](LICENSE).

---

*Externalize the residual stream. Inspect the codes. Measure what survives. Do not mistake a demo checkpoint for a deployed mind.*
