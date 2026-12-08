"""
Runtime helpers for the Neuralese CLI and examples.

This module deliberately keeps the heavy imports (torch / transformers / model)
inside functions so that ``import neuralese`` and ``neuralese --help`` stay fast
and can emit a useful error when the optional ML stack is missing.

The public objects are:

- ``NeuraleseConfig``: serializable model configuration.
- ``load_or_build``: load a checkpoint or build a deterministic dummy model.
- ``encode_text`` / ``decode_codes`` / ``reconstruction_metrics``.
- ``inspect_codes`` and checkpoint save/load helpers.

Everything here is a research harness. A checkpoint produced by this repository
is a real IdeaEncoder -> IdeaRVQ checkpoint, but until a decoder is trained the
only reconstruction available is latent-space reconstruction.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

LOGGER = logging.getLogger("neuralese")

CHECKPOINT_FORMAT = "neuralese-checkpoint-v1"
CONFIG_VERSION = 1
# Stable envelope version for the JSON CLI / tool contract. External harnesses
# can branch on this instead of guessing from CLI output.
SCHEMA_VERSION = "neuralese.tool.v1"
DEFAULT_TOKENIZER_ENV = "NEURALESE_TOKENIZER"
REPO_ROOT = Path(__file__).resolve().parent.parent


class NeuraleseError(RuntimeError):
    """A user-facing error with a non-zero CLI exit code."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class NeuraleseConfig:
    """Serializable configuration for the encoder + RVQ path.

    The defaults are chosen to run on a laptop CPU in a few seconds. They are
    intentionally small; they are not a claim about useful model scale.
    """

    config_version: int = CONFIG_VERSION
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 256
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    vocab_size: int = 0
    codebook_size: int = 256
    num_quantizers: int = 4
    decay: float = 0.99
    eps: float = 1e-5
    init_scale: float = 1.0
    dead_code_threshold: float = 0.01
    reset_every: int = 100
    compress_ratio: int = 4
    query_token_id: int = 0
    pad_token_id: int = 0
    share_embedding: bool = True
    linear_bias: bool = False
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | "NeuraleseConfig") -> "NeuraleseConfig":
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            raise NeuraleseError(f"Expected a config dict, got {type(data).__name__}")
        field_names = {field.name for field in dataclasses.fields(cls)}
        kwargs = {key: value for key, value in data.items() if key in field_names}
        try:
            return cls(**kwargs)
        except TypeError as exc:
            raise NeuraleseError(f"Invalid model config: {exc}") from exc

    @property
    def bandwidth_bits_per_step(self) -> float:
        """Upper bound on index bandwidth per query step (before entropy coding)."""
        return self.num_quantizers * math.log2(max(1, self.codebook_size))


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------


class ByteTokenizer:
    """Tiny deterministic fallback tokenizer (UTF-8 bytes + four specials).

    This is intentionally boring. It lets the CLI and tests exercise the real
    encoder + RVQ path without downloading a tokenizer or depending on a
    particular vocabulary. The bundled GPT-2 custom tokenizer is preferred when
    it is available.
    """

    def __init__(self):
        self.bos_token_id = 256
        self.eos_token_id = 257
        self.pad_token_id = 258
        self.query_token_id = 259
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.query_token = "<query>"
        self.name_or_path = "bytes"
        self.padding_side = "right"

    def __len__(self) -> int:
        return 260

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        specials = {
            self.bos_token_id,
            self.eos_token_id,
            self.pad_token_id,
            self.query_token_id,
        }
        data = bytes(int(i) for i in ids if not (skip_special_tokens and int(i) in specials))
        return data.decode("utf-8", errors="replace")


@dataclasses.dataclass
class TokenizerInfo:
    tokenizer: Any
    source: str
    vocab_size: int
    query_token_id: int
    pad_token_id: int


def _default_tokenizer_path() -> Optional[Path]:
    env_path = os.environ.get(DEFAULT_TOKENIZER_ENV)
    if env_path:
        return Path(env_path).expanduser()
    bundled = REPO_ROOT / "gpt2_custom_tok"
    if (bundled / "tokenizer.json").exists() or (bundled / "vocab.json").exists():
        return bundled
    return None


def load_tokenizer(path: Optional[str | Path] = None) -> TokenizerInfo:
    """Load the bundled/custom tokenizer, or fall back to ``ByteTokenizer``."""
    if isinstance(path, str) and path.strip().lower() == "bytes":
        return _finish_tokenizer(ByteTokenizer(), "bytes")

    candidate = Path(path).expanduser() if path else _default_tokenizer_path()
    if candidate is not None and not candidate.exists():
        raise NeuraleseError(
            f"Tokenizer path does not exist: {candidate}. "
            "Pass --tokenizer PATH, --tokenizer bytes, or set NEURALESE_TOKENIZER."
        )

    if candidate is None:
        LOGGER.warning(
            "No tokenizer found (looked for gpt2_custom_tok/). Falling back to the "
            "built-in byte tokenizer. Use --tokenizer PATH to select another one."
        )
        return _finish_tokenizer(ByteTokenizer(), "bytes")

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise NeuraleseError(
            "transformers is required to load a Hugging Face tokenizer. "
            "Install the project with `pip install -e .`, or use --tokenizer bytes."
        ) from exc

    try:
        tok = AutoTokenizer.from_pretrained(
            str(candidate),
            local_files_only=True,
            use_fast=True,
        )
    except Exception as exc:
        raise NeuraleseError(
            f"Could not load tokenizer from {candidate}: {exc}. "
            "Use --tokenizer bytes for a dependency-free fallback."
        ) from exc

    # The original training code guarantees these tokens exist. Do the same here
    # so query injection and padding have stable ids.
    needed = {}
    if tok.bos_token_id is None:
        needed["bos_token"] = "<bos>"
    if tok.eos_token_id is None:
        needed["eos_token"] = "<eos>"
    if tok.pad_token_id is None:
        needed["pad_token"] = "<pad>"
    query_id = tok.convert_tokens_to_ids("<query>")
    if query_id is None or query_id == tok.unk_token_id:
        needed["additional_special_tokens"] = ["<query>"]
    if needed:
        tok.add_special_tokens(needed)
        query_id = tok.convert_tokens_to_ids("<query>")

    if tok.pad_token_id is None or tok.bos_token_id is None or tok.eos_token_id is None:
        raise NeuraleseError(
            f"Tokenizer at {candidate} must define <bos>, <eos>, <pad>, and <query>."
        )
    if query_id is None or query_id < 0:
        raise NeuraleseError(f"Tokenizer at {candidate} does not expose a <query> token id.")

    return _finish_tokenizer(tok, str(candidate))


def _finish_tokenizer(tok: Any, source: str) -> TokenizerInfo:
    query_id = getattr(tok, "query_token_id", None)
    if query_id is None:
        query_id = tok.convert_tokens_to_ids("<query>")
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id
    return TokenizerInfo(
        tokenizer=tok,
        source=source,
        vocab_size=len(tok),
        query_token_id=int(query_id),
        pad_token_id=int(pad_id),
    )


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def _require_ml_stack():
    try:
        import torch  # noqa: F401
        from transformers import LlamaConfig  # noqa: F401
        from model import IdeaCodebook, QuantizerConfig  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise NeuraleseError(
            "The ML stack is not installed. Run `pip install -e .` "
            "(or install torch and transformers), then retry."
        ) from exc


def resolve_device(name: Optional[str]) -> torch.device:
    if name is None or str(name).lower() in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(str(name))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise NeuraleseError("CUDA was requested but is not available; use --device cpu.")
    return device


def build_model(
    config: NeuraleseConfig,
    tokenizer: Optional[TokenizerInfo] = None,
    device: str | torch.device = "cpu",
    seed: Optional[int] = None,
):
    """Build an ``IdeaCodebook`` from a :class:`NeuraleseConfig`."""
    _require_ml_stack()
    from transformers import LlamaConfig
    from model import IdeaCodebook, QuantizerConfig

    if tokenizer is not None:
        config.vocab_size = tokenizer.vocab_size
        config.query_token_id = tokenizer.query_token_id
        config.pad_token_id = tokenizer.pad_token_id

    if config.vocab_size <= 0:
        raise NeuraleseError("config.vocab_size must be set before building the model.")
    if config.query_token_id < 0 or config.query_token_id >= config.vocab_size:
        raise NeuraleseError(
            f"query_token_id={config.query_token_id} is outside vocab_size={config.vocab_size}"
        )
    if config.pad_token_id < 0 or config.pad_token_id >= config.vocab_size:
        raise NeuraleseError(
            f"pad_token_id={config.pad_token_id} is outside vocab_size={config.vocab_size}"
        )

    torch.manual_seed(config.seed if seed is None else seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed if seed is None else seed)

    encoder_cfg = LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        max_position_embeddings=config.max_position_embeddings,
        rms_norm_eps=config.rms_norm_eps,
        attention_dropout=config.attention_dropout,
        rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
        use_cache=False,
    )
    decoder_cfg = LlamaConfig(**encoder_cfg.to_dict())
    quantizer_cfg = QuantizerConfig(
        codebook_size=config.codebook_size,
        num_quantizers=config.num_quantizers,
        decay=config.decay,
        eps=config.eps,
        init_scale=config.init_scale,
        dead_code_threshold=config.dead_code_threshold,
        reset_every=config.reset_every,
    )

    model = IdeaCodebook(
        encoder_cfg,
        quantizer_cfg,
        decoder_cfg,
        compress_ratio=config.compress_ratio,
        query_token_id=config.query_token_id,
        pad_token_id=config.pad_token_id,
        max_length=config.max_position_embeddings,
        share_embedding=config.share_embedding,
        linear_bias=config.linear_bias,
    )
    model.to(device)
    model.eval()
    return model


def _calibration_text() -> str:
    # Long enough that ``initialize_from_data`` sees more samples than codebook
    # entries. This matters for the demo: a few dozen query steps make the
    # seeded codebooks full of duplicates.
    return (
        "Neuralese is the informal name for information carried in continuous "
        "latent states rather than readable tokens. This harness externalizes a "
        "residual stream through residual vector quantization so researchers can "
        "inspect, reconstruct, and red-team the resulting codes. "
        "Residual vector quantization maps a continuous activation onto a stack "
        "of codebooks, where each level quantizes the residual left by the "
        "previous level. The first level captures the dominant direction, and "
        "later levels capture progressively smaller corrections. "
        "The bundled dummy model is untrained: its codes are real RVQ outputs, "
        "but they carry no learned semantics. Train a checkpoint before drawing "
        "conclusions about what any particular code means. A monitor can inspect "
        "the codes, reconstruct the latent, and measure how much information "
        "survives quantization, but those measurements are diagnostics rather "
        "than proof of semantic content. Multi-agent systems can exchange hidden "
        "states directly, yet that channel is harder to audit than text. The goal "
        "of this harness is measurement, not a claim that any deployed model uses "
        "this exact scheme. Calibration only makes the codebook scale sensible; "
        "it does not train the encoder."
    )


@torch.no_grad()
def stabilize_dummy_encoder(model) -> None:
    """Give an untrained query-attention block a deterministic self-attention init.

    A randomly initialized softmax attention over the whole sequence tends to
    average every position, so every query step collapses to nearly the same
    vector. That is a property of the untrained encoder, not of RVQ, but it makes
    the first-run demo look broken: all query steps receive code 0.

    This initialization makes the final query layer attend to its own position
    (q and k projections are identity-like), so the dummy model exposes real
    variation from the backbone instead of a constant average. It adds no learned
    semantics and does not train the encoder. Trained checkpoints are never
    touched; this function is only used when building the demo model.
    """
    final = model.encoder.final_layer
    dim = final.q_proj.in_features
    eye = torch.eye(dim, device=final.q_proj.weight.device, dtype=final.q_proj.weight.dtype)
    final.q_proj.weight.copy_(eye)
    if final.q_proj.bias is not None:
        final.q_proj.bias.zero_()
    # GQA key/value projections can be narrower than the model width, so map the
    # first ``out_features`` rows onto the matching input coordinates.
    for proj in (final.k_proj, final.v_proj):
        out = proj.out_features
        proj.weight.zero_()
        for row in range(out):
            proj.weight[row, row % dim] = 1.0
        if proj.bias is not None:
            proj.bias.zero_()
    final.o_proj.weight.copy_(eye)
    if final.o_proj.bias is not None:
        final.o_proj.bias.zero_()
    # Keep the FFN as a small perturbation rather than a dominant random map.
    for parameter in final.ffn.parameters():
        parameter.mul_(0.1)


def calibrate_dummy_model(
    model,
    tokenizer: TokenizerInfo,
    config: NeuraleseConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Seed the dummy RVQ codebooks from real encoder activations.

    A randomly initialized encoder produces activations at a very different scale
    than a trained one. Data-aware initialization makes the demo path exercise a
    sensible nearest-neighbour regime instead of assigning every step to one code.
    """
    text = _calibration_text()
    batch = prepare_batch(tokenizer, text, config.max_position_embeddings, config.compress_ratio)
    with torch.no_grad():
        _, _, commitment, compressed, valid = model.encode(
            batch["input_ids"].to(device), batch["attention_mask"].to(device)
        )
        model.quantizer.initialize_from_data(compressed, valid)
        # Re-run once so the returned diagnostics reflect the initialized codebooks.
        _, indices, commitment, compressed, valid = model.encode(
            batch["input_ids"].to(device), batch["attention_mask"].to(device)
        )
    return {
        "calibration_text_tokens": batch["seq_len"],
        "calibration_query_steps": int(indices.shape[1]),
        "calibration_commitment_loss": float(commitment.detach().cpu()),
        "calibration_codes": indices[0].tolist(),
    }


def default_config() -> NeuraleseConfig:
    return NeuraleseConfig()


def build_demo_bundle(
    tokenizer_path: Optional[str | Path] = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
    calibrate: bool = True,
) -> Tuple[Any, NeuraleseConfig, TokenizerInfo, Dict[str, Any]]:
    """Build the deterministic, untrained demo model used when no checkpoint is given."""
    tokenizer_info = load_tokenizer(tokenizer_path)
    config = default_config()
    config.seed = int(seed)
    # A 64-entry codebook and two RVQ levels keep the untrained demo legible:
    # more levels mostly quantize numerical noise once the first level has
    # captured the dominant direction. Trained checkpoints can use any size.
    config.codebook_size = 64
    config.num_quantizers = 2
    # One query per token makes the demo's codes track the input instead of a
    # heavily pooled summary. The trained path uses compress_ratio from config.
    config.compress_ratio = 1
    config.vocab_size = tokenizer_info.vocab_size
    config.query_token_id = tokenizer_info.query_token_id
    config.pad_token_id = tokenizer_info.pad_token_id

    resolved = resolve_device(str(device))
    model = build_model(config, tokenizer_info, device=resolved, seed=seed)
    stabilize_dummy_encoder(model)
    meta: Dict[str, Any] = {
        "source": "dummy",
        "calibrated": False,
        "stabilized": True,
        "seed": int(seed),
        "device": str(resolved),
    }
    if calibrate:
        try:
            meta.update(calibrate_dummy_model(model, tokenizer_info, config, resolved))
            meta["calibrated"] = True
        except Exception as exc:
            # Calibration is an optimization, not a correctness requirement.
            LOGGER.warning("Dummy codebook calibration failed (%s); using random initialization.", exc)
    return model, config, tokenizer_info, meta


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: str | Path,
    model,
    config: NeuraleseConfig,
    tokenizer_info: Optional[TokenizerInfo] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    destination = Path(path).expanduser()
    if destination.parent and not destination.parent.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "config": config.to_dict(),
        "state_dict": model.state_dict(),
        "metadata": {
            "tokenizer": tokenizer_info.source if tokenizer_info is not None else None,
            "vocab_size": config.vocab_size,
            "query_token_id": config.query_token_id,
            "pad_token_id": config.pad_token_id,
            **(metadata or {}),
        },
    }
    torch.save(payload, destination)
    LOGGER.info("Saved checkpoint to %s", destination)
    return destination


def _safe_torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as safe_exc:
        LOGGER.warning(
            "Safe checkpoint load failed (%s); retrying with weights_only=False. "
            "Only load checkpoints you trust.",
            safe_exc,
        )
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except Exception as exc:
            raise NeuraleseError(f"Could not load checkpoint {path}: {exc}") from exc


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    config_override: Optional[NeuraleseConfig | Dict[str, Any]] = None,
    tokenizer_info: Optional[TokenizerInfo] = None,
    tokenizer_path: Optional[str | Path] = None,
):
    """Load a checkpoint in the repository format (or a compatible state dict).

    The tokenizer is resolved from (in order): the explicit ``tokenizer_info``,
    ``tokenizer_path``, the checkpoint metadata, or the bundled default.
    Returns ``(model, config, tokenizer_info, metadata)``.
    """
    _require_ml_stack()
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.exists():
        raise NeuraleseError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Create one with `neuralese checkpoint --output demo.pt`."
        )
    if checkpoint_path.is_dir():
        raise NeuraleseError(f"Checkpoint path is a directory, not a file: {checkpoint_path}")

    resolved = resolve_device(str(device))
    payload = _safe_torch_load(checkpoint_path, resolved)

    metadata: Dict[str, Any] = {}
    state_dict = None
    raw_config = None

    if isinstance(payload, torch.nn.Module):
        model = payload
        raw_config = getattr(payload, "neuralese_config", None)
        metadata = {"source": "module"}
    elif isinstance(payload, dict):
        metadata = dict(payload.get("metadata") or {})
        raw_config = payload.get("config") or payload.get("model_config") or payload.get("cfg")
        state_dict = (
            payload.get("state_dict")
            or payload.get("model_state_dict")
            or payload.get("model")
        )
        if isinstance(state_dict, torch.nn.Module):
            model = state_dict
            state_dict = None
            metadata.setdefault("source", "module")
        else:
            model = None
        # Accept a raw state_dict (an OrderedDict of tensors) as a fallback.
        if state_dict is None and payload and all(
            isinstance(value, torch.Tensor) for value in payload.values()
        ):
            state_dict = payload
            metadata.setdefault("source", "raw_state_dict")
    else:
        raise NeuraleseError(
            f"Unsupported checkpoint object ({type(payload).__name__}). "
            "Expected a dict from neuralese.runtime.save_checkpoint."
        )

    # Resolve the tokenizer before building the model. Checkpoints saved by
    # save_checkpoint() record their tokenizer source ("bytes", a local path,
    # or an HF id), so `--checkpoint demo.pt` works without re-specifying it.
    if tokenizer_info is None:
        tokenizer_source = tokenizer_path or metadata.get("tokenizer")
        tokenizer_info = load_tokenizer(tokenizer_source)

    if config_override is not None:
        raw_config = config_override
    if raw_config is None:
        if state_dict is None:
            raise NeuraleseError(
                "Checkpoint has no config. Save it with neuralese.runtime.save_checkpoint "
                "or pass --config model_config.json."
            )
        raw_config = infer_config_from_state_dict(state_dict, tokenizer_info=tokenizer_info)
        LOGGER.warning("Checkpoint had no config; inferred one from tensor shapes.")

    config = NeuraleseConfig.from_dict(raw_config)

    if model is None:
        if tokenizer_info is not None:
            config.vocab_size = tokenizer_info.vocab_size
            config.query_token_id = tokenizer_info.query_token_id
            config.pad_token_id = tokenizer_info.pad_token_id
        model = build_model(config, tokenizer=None, device=resolved)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise NeuraleseError(
                f"Checkpoint state_dict does not match the built model:\n{exc}\n"
                "Check that the checkpoint's config and tokenizer are the ones used in training."
            ) from exc

    model.to(resolved)
    model.eval()
    metadata.setdefault("source", "checkpoint")
    metadata["path"] = str(checkpoint_path)
    return model, config, tokenizer_info, metadata


def _strip_state_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if state_dict and all(key.startswith("model.") for key in state_dict):
        return {key[len("model."):]: value for key, value in state_dict.items()}
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key[len("module."):]: value for key, value in state_dict.items()}
    return state_dict


def infer_config_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    tokenizer_info: Optional[TokenizerInfo] = None,
) -> Dict[str, Any]:
    """Best-effort config inference for a raw state dict.

    A raw state dict cannot encode every architectural choice (for example the
    number of attention heads). This infers what is unambiguous and requires a
    tokenizer for the special-token ids. Prefer saving a config with the model.
    """
    state = _strip_state_prefix(dict(state_dict))
    embedding = state.get("embedding.weight")
    if embedding is None or embedding.ndim != 2:
        raise NeuraleseError(
            "Cannot infer config: missing `embedding.weight`. "
            "Pass --config with a NeuraleseConfig JSON file."
        )
    vocab_size, hidden_size = int(embedding.shape[0]), int(embedding.shape[1])

    layer_ids = {
        int(key.split(".")[3])
        for key in state
        if key.startswith("encoder.backbone.layers.")
    }
    backbone_layers = (max(layer_ids) + 1) if layer_ids else 1

    ff_up = state.get("encoder.final_layer.ffn.up.weight")
    intermediate_size = int(ff_up.shape[0] // 2) if ff_up is not None else hidden_size * 4

    k_proj = state.get("encoder.final_layer.k_proj.weight")
    kv_out = int(k_proj.shape[0]) if k_proj is not None else hidden_size

    # A raw state dict cannot reveal the head count: q_proj/o_proj are always
    # (hidden, hidden), and k_proj/v_proj only reveal kv_heads * head_dim.
    # Prefer a conventional 8 heads (then 16/4/32/...) and verify the KV shape.
    candidates = [h for h in range(1, min(hidden_size, 64) + 1) if hidden_size % h == 0]
    preferred = [8, 16, 4, 32, 2, 1]
    ordered = [h for h in preferred if h in candidates] + [h for h in candidates if h not in preferred]
    choice = None
    for heads in ordered:
        if (kv_out * heads) % hidden_size != 0:
            continue
        kv_heads = (kv_out * heads) // hidden_size
        if 1 <= kv_heads <= heads:
            choice = (heads, kv_heads)
            break
    num_heads, num_kv_heads = choice or (8 if hidden_size % 8 == 0 else 1, 1)

    quant = state.get("quantizer.embeddings")
    if quant is None or quant.ndim != 3:
        raise NeuraleseError("Cannot infer RVQ config: missing `quantizer.embeddings`.")
    num_quantizers, codebook_size, _ = (int(x) for x in quant.shape)

    if tokenizer_info is not None:
        query_id = tokenizer_info.query_token_id
        pad_id = tokenizer_info.pad_token_id
        vocab_size = tokenizer_info.vocab_size
    else:
        query_id = vocab_size - 1
        pad_id = max(0, vocab_size - 2)

    return NeuraleseConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=backbone_layers + 1,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        vocab_size=vocab_size,
        codebook_size=codebook_size,
        num_quantizers=num_quantizers,
        query_token_id=query_id,
        pad_token_id=pad_id,
    ).to_dict()


# ---------------------------------------------------------------------------
# Loading / building the runtime bundle
# ---------------------------------------------------------------------------


def load_or_build(
    checkpoint: Optional[str | Path] = None,
    tokenizer_path: Optional[str | Path] = None,
    device: str | torch.device = "auto",
    seed: int = 0,
    config_path: Optional[str | Path] = None,
    calibrate: bool = True,
):
    """Return ``(model, config, tokenizer_info, metadata)``.

    With no checkpoint, a deterministic, calibrated dummy model is built. The
    metadata's ``source`` field is ``"dummy"`` or ``"checkpoint"``.
    """
    resolved = resolve_device(str(device))
    if checkpoint is None:
        return build_demo_bundle(
            tokenizer_path=tokenizer_path,
            device=resolved,
            seed=seed,
            calibrate=calibrate,
        )

    if not Path(checkpoint).expanduser().exists():
        raise NeuraleseError(
            f"Checkpoint not found: {checkpoint}. "
            "Create one with `neuralese checkpoint --output demo.pt`."
        )

    override = None
    if config_path is not None:
        config_file = Path(config_path).expanduser()
        if not config_file.exists():
            raise NeuraleseError(f"Config file not found: {config_file}")
        try:
            override = json.loads(config_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise NeuraleseError(f"Config file is not valid JSON: {config_file}: {exc}") from exc

    model, config, tokenizer_info, metadata = load_checkpoint(
        checkpoint,
        device=resolved,
        config_override=override,
        tokenizer_path=tokenizer_path,
    )
    metadata.setdefault("device", str(resolved))
    return model, config, tokenizer_info, metadata


# ---------------------------------------------------------------------------
# Encoding / decoding
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class EncodingResult:
    text: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    codes: torch.Tensor  # (1, Q, M)
    quantized: torch.Tensor  # (1, Q, D)
    compressed: torch.Tensor  # (1, Q, D)
    valid_mask: torch.Tensor  # (1, Q)
    commitment_loss: float
    content_tokens: int
    seq_len: int
    truncated: bool = False

    @property
    def valid_codes(self) -> torch.Tensor:
        return self.codes[0][self.valid_mask[0]]


def prepare_batch(
    tokenizer_info: TokenizerInfo,
    text: str,
    max_position_embeddings: int,
    compress_ratio: int,
) -> Dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise NeuraleseError("Input text is empty. Pass a non-empty string to encode.")

    tok = tokenizer_info.tokenizer
    ids = tok.encode(text, add_special_tokens=False)
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()

    # insert_queries_frequency adds ceil(L / k) queries. Keep the inserted
    # sequence inside the encoder's positional budget.
    k = max(1, int(compress_ratio))
    max_input = max(3, (int(max_position_embeddings) * k) // (k + 1))
    max_content = max(1, max_input - 2)
    truncated = len(ids) > max_content
    ids = list(ids[:max_content])

    seq = [tokenizer_info.tokenizer.bos_token_id] + ids + [tokenizer_info.tokenizer.eos_token_id]
    input_ids = torch.tensor([seq], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "content_tokens": len(ids),
        "seq_len": len(seq),
        "truncated": truncated,
    }


def encode_text(
    model,
    config: NeuraleseConfig,
    tokenizer_info: TokenizerInfo,
    text: str,
    device: str | torch.device = "auto",
    max_length: Optional[int] = None,
) -> EncodingResult:
    resolved = resolve_device(str(device))
    max_pos = int(max_length or config.max_position_embeddings)
    if max_pos < 4:
        raise NeuraleseError("--max-length must be at least 4.")
    if max_pos > config.max_position_embeddings:
        LOGGER.warning(
            "Requested --max-length %d exceeds the model's positional table (%d); "
            "using %d.",
            max_pos,
            config.max_position_embeddings,
            config.max_position_embeddings,
        )
        max_pos = config.max_position_embeddings

    batch = prepare_batch(tokenizer_info, text, max_pos, config.compress_ratio)
    input_ids = batch["input_ids"].to(resolved)
    attention_mask = batch["attention_mask"].to(resolved)
    model.eval()
    with torch.no_grad():
        quantized, codes, commitment, compressed, valid = model.encode(input_ids, attention_mask)

    return EncodingResult(
        text=text,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        codes=codes.detach().cpu(),
        quantized=quantized.detach().cpu(),
        compressed=compressed.detach().cpu(),
        valid_mask=valid.detach().cpu(),
        commitment_loss=float(commitment.detach().cpu()),
        content_tokens=batch["content_tokens"],
        seq_len=batch["seq_len"],
        truncated=batch["truncated"],
    )


def parse_codes(
    codes: str | Sequence[int] | torch.Tensor,
    num_quantizers: int,
    codebook_size: int,
) -> torch.Tensor:
    """Parse user codes into a (steps, num_quantizers) long tensor."""
    if isinstance(codes, str):
        pieces = [piece.strip() for piece in codes.replace(";", ",").split(",")]
        pieces = [piece for piece in pieces if piece]
        if not pieces:
            raise NeuraleseError("--codes is empty; pass comma-separated integers.")
        try:
            values = [int(piece) for piece in pieces]
        except ValueError as exc:
            raise NeuraleseError("--codes must be comma-separated integers.") from exc
    elif isinstance(codes, torch.Tensor):
        values = [int(v) for v in codes.reshape(-1).tolist()]
    else:
        values = [int(v) for v in codes]

    if len(values) % num_quantizers != 0:
        raise NeuraleseError(
            f"Got {len(values)} codes, which is not divisible by "
            f"num_quantizers={num_quantizers}. Pass one code per RVQ level per step."
        )
    for value in values:
        if value < -1 or value >= codebook_size:
            raise NeuraleseError(
                f"Code {value} is outside the valid range [-1, {codebook_size - 1}]."
            )
    return torch.tensor(values, dtype=torch.long).view(-1, num_quantizers)


def decode_codes(model, codes: torch.Tensor) -> torch.Tensor:
    if codes.ndim == 2:
        codes = codes.unsqueeze(0)
    if codes.ndim != 3:
        raise NeuraleseError(f"Expected codes with shape (steps, levels), got {tuple(codes.shape)}")
    device = model.quantizer.embeddings.device
    with torch.no_grad():
        return model.decode(codes.to(device)).cpu()


def reconstruction_metrics(
    reference: torch.Tensor,
    reconstructed: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    if reference.shape != reconstructed.shape:
        raise NeuraleseError(
            f"Shape mismatch for reconstruction metrics: {tuple(reference.shape)} vs "
            f"{tuple(reconstructed.shape)}"
        )
    ref = reference.reshape(-1, reference.shape[-1]).float()
    rec = reconstructed.reshape(-1, reconstructed.shape[-1]).float()
    if valid_mask is not None:
        mask = valid_mask.reshape(-1).bool()
        ref = ref[mask]
        rec = rec[mask]
    if ref.numel() == 0:
        raise NeuraleseError("No valid query steps to score.")

    mse = torch.mean((ref - rec) ** 2).item()
    rmse = math.sqrt(mse)
    ref_norm = torch.linalg.vector_norm(ref, dim=-1)
    rec_norm = torch.linalg.vector_norm(rec, dim=-1)
    cosine = torch.nn.functional.cosine_similarity(ref, rec, dim=-1).mean().item()
    relative_l2 = (
        torch.linalg.vector_norm(ref - rec).item()
        / max(torch.linalg.vector_norm(ref).item(), 1e-12)
    )
    variance = torch.var(ref, unbiased=False).item()
    variance_explained = 1.0 - (mse / variance) if variance > 0 else 0.0
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "cosine_similarity": float(cosine),
        "relative_l2": float(relative_l2),
        "variance_explained": float(variance_explained),
        "mean_reference_norm": float(ref_norm.mean().item()),
        "mean_reconstructed_norm": float(rec_norm.mean().item()),
        "valid_steps": int(ref.shape[0]),
    }


def codebook_usage(codes: torch.Tensor, codebook_size: int) -> List[Dict[str, Any]]:
    """Per-level unique-code and entropy summary for a (steps, levels) tensor."""
    if codes.ndim != 2:
        raise NeuraleseError("codebook_usage expects codes with shape (steps, levels).")
    out = []
    for level in range(codes.shape[1]):
        values = codes[:, level]
        values = values[values >= 0]
        n = int(values.numel())
        unique = int(torch.unique(values).numel())
        if n == 0:
            entropy = 0.0
            perplexity = 0.0
        else:
            counts = torch.bincount(values, minlength=codebook_size).float()
            probs = counts[counts > 0] / n
            entropy = max(0.0, float(-(probs * probs.log2()).sum().item()))
            perplexity = float(2.0 ** entropy)
        out.append(
            {
                "level": level,
                "codes": n,
                "unique_codes": unique,
                "codebook_size": codebook_size,
                "coverage": unique / max(1, codebook_size),
                "entropy_bits": entropy,
                "perplexity": perplexity,
            }
        )
    return out


def level_contribution_norms(model, codes: torch.Tensor) -> List[float]:
    """Mean L2 norm contributed by each RVQ level for the given codes."""
    if codes.ndim == 2:
        codes = codes.unsqueeze(0)
    embeddings = model.quantizer.embeddings
    norms = []
    for level in range(codes.shape[-1]):
        idx = codes[..., level]
        valid = idx >= 0
        if valid.any():
            vectors = embeddings[level][idx[valid].clamp_min(0)]
            norms.append(float(vectors.norm(dim=-1).mean().item()))
        else:
            norms.append(0.0)
    return norms


def inspect_codes(model, codes: torch.Tensor) -> Dict[str, Any]:
    """Return nearest-code statistics for each (step, level) code."""
    if codes.ndim == 1:
        codes = codes.unsqueeze(0)
    if codes.ndim != 2:
        raise NeuraleseError("inspect_codes expects a (steps, levels) tensor.")
    codebook_size = int(model.quantizer.codebook_size)
    embeddings = model.quantizer.embeddings.detach().cpu()
    rows = []
    for step in range(codes.shape[0]):
        for level in range(codes.shape[1]):
            code = int(codes[step, level])
            if code < 0:
                rows.append(
                    {
                        "step": step,
                        "level": level,
                        "code": code,
                        "padding": True,
                    }
                )
                continue
            vectors = embeddings[level]
            vector = vectors[code]
            distances = torch.linalg.vector_norm(vectors - vector, dim=-1)
            distances[code] = float("inf")
            nearest_other = float(distances.min().item()) if vectors.shape[0] > 1 else float("inf")
            rows.append(
                {
                    "step": step,
                    "level": level,
                    "code": code,
                    "padding": False,
                    "vector_norm": float(vector.norm().item()),
                    "nearest_other_distance": nearest_other,
                    "codebook_mean_norm": float(vectors.norm(dim=-1).mean().item()),
                }
            )
    return {
        "shape": [int(codes.shape[0]), int(codes.shape[1])],
        "rows": rows,
        "usage": codebook_usage(codes, codebook_size),
        "level_contribution_norms": level_contribution_norms(model, codes),
    }


def format_table(rows: List[Dict[str, Any]], columns: Sequence[str]) -> str:
    """Small dependency-free table formatter for CLI output."""
    if not rows:
        return ""
    widths = {column: len(column) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(widths[column], len(str(row.get(column, ""))))
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    divider = "  ".join("-" * widths[column] for column in columns)
    lines = [header, divider]
    for row in rows:
        lines.append(
            "  ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns)
        )
    return "\n".join(lines)


def json_default(value: Any):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def encoding_summary(result: EncodingResult) -> Dict[str, Any]:
    valid = result.valid_mask
    codes = result.codes
    return {
        "text": result.text,
        "content_tokens": result.content_tokens,
        "sequence_length": result.seq_len,
        "truncated": result.truncated,
        "query_steps": int(codes.shape[1]),
        "num_quantizers": int(codes.shape[2]),
        "codes": codes[0].tolist(),
        "valid_codes": result.valid_codes.tolist(),
        "valid_steps": int(valid.sum().item()),
        "commitment_loss": result.commitment_loss,
        "mean_latent_norm": float(
            result.compressed[valid].norm(dim=-1).mean().item()
        ) if bool(valid.any()) else 0.0,
        "mean_quantized_norm": float(
            result.quantized[valid].norm(dim=-1).mean().item()
        ) if bool(valid.any()) else 0.0,
    }


def model_info(
    config: "NeuraleseConfig",
    tokenizer_info: "TokenizerInfo",
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Stable, JSON-serializable model metadata for the CLI and tool contract."""
    return {
        "source": meta.get("source", "unknown"),
        "checkpoint": meta.get("path"),
        "calibrated": bool(meta.get("calibrated", False)),
        "stabilized": bool(meta.get("stabilized", False)),
        "device": meta.get("device"),
        "tokenizer": tokenizer_info.source,
        "tokenizer_vocab_size": tokenizer_info.vocab_size,
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "codebook_size": config.codebook_size,
        "num_quantizers": config.num_quantizers,
        "compress_ratio": config.compress_ratio,
        "bandwidth_bits_per_step": config.bandwidth_bits_per_step,
        "seed": config.seed,
    }


def quantizer_stats(model, config: "NeuraleseConfig") -> List[Dict[str, Any]]:
    """Per-level code norm and EMA-mass diagnostics."""
    quant = model.quantizer.embeddings.detach().cpu()
    cluster = model.quantizer.ema_cluster_size.detach().cpu()
    rows = []
    for level in range(config.num_quantizers):
        vectors = quant[level]
        rows.append(
            {
                "level": level,
                "mean_norm": float(vectors.norm(dim=-1).mean().item()),
                "std": float(vectors.std().item()),
                "codes_with_ema_mass": int((cluster[level] > 0).sum().item()),
            }
        )
    return rows
