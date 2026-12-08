# Neuralese

**Externalizing Latent Reasoning for Monitorability, Red-Teaming, and Mechanistic Experimentation**

[![CI](https://github.com/NullLabTests/Neuralese/actions/workflows/ci.yml/badge.svg)](https://github.com/NullLabTests/Neuralese/actions/workflows/ci.yml)
![status: research preview](https://img.shields.io/badge/status-research%20preview-orange)
![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![tool schema: v1](https://img.shields.io/badge/tool%20schema-neuralese.tool.v1-2f81f7)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

A research harness that turns a continuous residual-stream representation into
an explicit stack of residual-vector-quantization (RVQ) codes — then lets you
inspect, decode, and measure those codes from Python, the CLI, or an MCP tool
server.

```text
text ──► IdeaEncoder ──► IdeaRVQ ──► [level 0 code, level 1 code, ...] ──► latent
                                      inspect · reconstruct · fidelity
```

![Neuralese Banner](banner.png)

![Terminal demo: encode text, then measure latent fidelity](docs/demo.gif)

> **Neuralese** is the informal name for high-bandwidth information that models
> pass through residual streams or continuous hidden states instead of (or in
> addition to) human-readable tokens. This project makes a practical version of
> that channel externally usable: encode, inspect, reconstruct, and red-team
> latent codes.

> [!IMPORTANT]
> **Research preview, not production readiness.** v0.2.1 ships a working
> encode → inspect → latent-reconstruct path, checkpoint loading, tests,
> examples, and a tool/MCP surface. It does **not** ship a text decoder, a
> trained release checkpoint, a monitor, or a control mechanism. The default
> model is deliberately untrained. Treat every code as an experimental
> measurement, not as ground truth about what a model is "thinking."

---

## Quickstart (60 seconds)

```bash
git clone https://github.com/NullLabTests/Neuralese.git
cd Neuralese
python -m venv .venv && source .venv/bin/activate
pip install -e .

neuralese encode "The model reasons by passing residual vectors."
```

Real output from a fresh checkout (no checkpoint, CPU):

```text
Model: dummy (untrained) [calibrated] | device=cpu | vocab=50261 | RVQ=2x64 | compression=1:1 | tokenizer=gpt2_custom_tok
Text: "The model reasons by passing residual vectors."
Tokens: 8 content token(s) -> 10 encoder token(s); 10 query step(s)
  step 00:   54,   37
  step 01:   28,   37
  step 02:   30,   37
  step 03:   55,   37
  step 04:   28,   54
  step 05:   28,   37
  step 06:   28,   37
  step 07:   28,   11
  step 08:   28,   53
  step 09:   28,   53
Commitment loss: 0.150964 | mean latent norm: 5.3960 | mean quantized norm: 4.1448
```

Now measure what survives quantization:

```bash
neuralese fidelity --text "How much latent information survives RVQ?"
```

```text
Latent reconstruction fidelity:
  MSE=0.077716  RMSE=0.278775  cosine=0.8864
  relative L2=0.4657  variance explained=0.7748
Codebook usage:
  level 0: 4/64 unique, entropy=1.57 bits, perplexity=2.97
  level 1: 5/64 unique, entropy=2.25 bits, perplexity=4.75
```

**Read that number honestly.** It is latent-space fidelity for a *calibrated
but untrained* model: it measures how much of the encoder's own latent survives
RVQ, not whether the codes carry learned meaning. A trained checkpoint is
required before codebook semantics mean anything. The point of the quickstart is
that the plumbing, metrics, and tool surface are real and runnable today.

## Use it as a tool or skill

The same five operations are exposed through three transports, all with the
same versioned JSON envelope (`schema_version: "neuralese.tool.v1"`):

| Operation | What it returns |
| --- | --- |
| `neuralese_encode` | RVQ codes per step and level, latent norms, commitment loss |
| `neuralese_inspect` | codebook vector norms, nearest-other-code distance, coverage |
| `neuralese_reconstruct` | a continuous latent from codes (**not text**) |
| `neuralese_fidelity` | MSE / cosine / relative L2 / variance explained |
| `neuralese_info` | model, tokenizer, quantizer, bandwidth configuration |

### Python API

```python
from neuralese.tool import NeuraleseTool

tool = NeuraleseTool(tokenizer="bytes")          # or checkpoint="model.pt"
result = tool.call("neuralese_encode", {"text": "Agents exchange latents."})
print(result["result"]["codes"])
```

### CLI JSON

Every command has a JSON path, and the tool surface can be called directly:

```bash
neuralese schema --json
neuralese call neuralese_encode --tokenizer bytes \
  --arguments '{"text": "Agents exchange latents."}'
```

### MCP server

The repo ships a dependency-free MCP stdio server, so an external agent harness
can discover and call Neuralese without importing Python:

```json
{
  "mcpServers": {
    "neuralese": {
      "command": "python",
      "args": ["-m", "neuralese.mcp_server", "--tokenizer", "bytes"]
    }
  }
}
```

```bash
python examples/05_mcp_stdio.py     # end-to-end stdio handshake
```

### Agent skill

```bash
neuralese skill --copy-to .opencode/skill/neuralese
```

The manifest tells a calling agent when to use the tools, which claims are not
allowed, and how to check whether it is looking at the untrained demo or a real
checkpoint. See [`integrations/README.md`](integrations/README.md).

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
- A tool surface: Python API, JSON CLI, dependency-free MCP server, and an installable agent skill manifest.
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

The original training attempt is retained as a historical reference in
`experimental/legacy_train.py`; it targets an older API and is **not runnable**.
The working pieces (`dataloader.py` streaming loader, `optimizer.py`) remain at
the repository root. A custom GPT-2 tokenizer lives in `gpt2_custom_tok/`. The
text decoder and a matched end-to-end training loop are **not** complete; see
[Limitations](#limitations-and-known-issues).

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

The optional `train` extra installs the streaming-data dependencies retained for
future training work. There is no supported training command yet; see
`experimental/README.md`.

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

# Harness-facing surface: schema, direct tool calls, skill install
neuralese schema --json
neuralese call neuralese_encode --tokenizer bytes \
  --arguments '{"text": "Agents exchange latents."}'
neuralese skill --copy-to .opencode/skill/neuralese
```

### Inspect and reconstruct

```text
$ neuralese reconstruct --codes 40,9,7,4 --tokenizer bytes
Model: dummy (untrained) [calibrated] | device=cpu | vocab=260 | RVQ=2x64 | compression=1:1 | tokenizer=bytes
Source: --codes
Codes: 2 step(s) x 2 level(s) -> latent (2, 64)
Mean latent norm: 3.9431
Per-level contribution norms: 3.9146, 0.1446
Note: this is a latent-space reconstruction; the text decoder is not implemented.
```

The per-level norms make the residual structure visible: level 0 carries the
dominant direction, and level 1 is a small correction. That is exactly what RVQ
is supposed to do, and it is measurable rather than asserted.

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

# harness-facing Python API: tool schema, encode, fidelity, reconstruct
python examples/04_tool_call.py

# end-to-end MCP stdio handshake + tool call
python examples/05_mcp_stdio.py
```

Pass `--checkpoint path.pt` to the Python examples to use a trained model.

## Project layout

```text
Neuralese/
├── banner.png
├── CITATION.cff
├── LICENSE
├── README.md
├── AGENTS.md                  # Guidance for coding agents
├── REVISION_NOTES.md          # Notes on the mature packaging revision
├── pyproject.toml
├── requirements.txt
├── model.py                   # IdeaEncoder / IdeaRVQ / IdeaCodebook
├── dataloader.py              # Packed streaming data path
├── optimizer.py               # Loss / optimizer / training loop
├── gpt2_custom_tok/           # Bundled GPT-2 tokenizer with <query>/<pad>/<bos>/<eos>
├── neuralese/
│   ├── __init__.py
│   ├── cli.py                 # encode / inspect / reconstruct / fidelity / schema / call / skill
│   ├── runtime.py             # config, tokenizer, dummy model, checkpoint I/O, metrics
│   ├── tool.py                # stable Python tool surface + JSON schemas
│   ├── mcp_server.py          # dependency-free MCP stdio server
│   └── skill/SKILL.md         # installable agent skill manifest
├── integrations/              # MCP config + integration notes
├── docs/
│   ├── demo.gif               # Terminal demo (encode -> fidelity)
│   └── social-preview.png     # 1280x640 GitHub social preview
├── experimental/
│   ├── README.md              # why the legacy training path is quarantined
│   └── legacy_train.py        # historical reference; exits with an explanation
├── tests/
│   ├── test_quantizer.py      # RVQ mask, decode, init, dead-code reset
│   ├── test_cli.py            # end-to-end CLI and checkpoint roundtrip
│   └── test_tool.py           # Python API, CLI JSON, MCP protocol
└── examples/
    ├── 01_encode_inspect.py
    ├── 02_reconstruct_latent.py
    ├── 03_checkpoint_cli.sh
    ├── 04_tool_call.py
    └── 05_mcp_stdio.py
```

## What changed in v0.2.1

- **The first-run demo no longer collapses.** The untrained query-attention block
  now gets a deterministic self-attention initialization, so the demo produces
  varied codes instead of a wall of `0`s. Calibration text was lengthened so the
  seeded codebooks are not built from duplicate samples. This is an
  initialization fix, not training.
- **Added a harness-facing tool surface.** `neuralese.tool` exposes five
  operations with a versioned JSON envelope; `neuralese schema` and
  `neuralese call` expose the same operations over the CLI.
- **Added a dependency-free MCP server** (`python -m neuralese.mcp_server`) and
  an installable agent skill manifest (`neuralese skill --copy-to ...`).
- **Quarantined the broken training script.** `experimental/legacy_train.py`
  now exits with an explanation instead of raising `ImportError`; the README and
  `experimental/README.md` say exactly what is missing.
- **Added CI, `CITATION.cff`, and a test badge.**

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
2. **The default model is untrained.** Its codes are real RVQ outputs, but they carry no learned semantics. The calibration step only makes the codebook scale sensible; the stabilization step only stops the untrained attention from averaging every position. Neither trains the encoder.
3. **No release checkpoint is included and no training command is supported.** The legacy script is quarantined under `experimental/` because it targets an older API and imports a decoder that does not exist. Training a usable checkpoint is future work.
4. **Remaining model TODOs.** Query-injection ergonomics and full attention-mask materialization still need work. The encoder currently runs the backbone bidirectionally; see the notes at the top of `model.py`.
5. **Codebook utilization is not quality.** Unique-code counts and entropy are diagnostics, not proof that a latent factor is meaningful.
6. **No production guarantees.** There is no threat model, no adversarial robustness claim, no monitoring SLA, and no claim of frontier-model coverage.
7. **Attribution and lineage are preserved.** The original experimental code remains largely intact; v0.2.1 is a harness, correctness, and integration revision, not a rewrite of the research idea.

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
