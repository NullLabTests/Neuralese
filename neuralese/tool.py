"""
Tool interface for external agent harnesses.

This module is the stable, harness-facing surface. It lets another agent,
workflow engine, or MCP server:

- discover the available operations as JSON Schema tool definitions;
- call them through one Python object (``NeuraleseTool``);
- get JSON-serializable results with a versioned envelope.

The CLI exposes the same operations through ``neuralese schema`` and
``neuralese call``. The MCP server in ``neuralese.mcp_server`` wraps this module.

Everything is read-only with respect to the user's filesystem. Latents and codes
are model outputs, not executable content; treat them as untrusted data.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

from .runtime import (
    SCHEMA_VERSION,
    NeuraleseError,
    codebook_usage,
    decode_codes,
    encode_text,
    encoding_summary,
    inspect_codes,
    level_contribution_norms,
    load_or_build,
    model_info,
    parse_codes,
    quantizer_stats,
    reconstruction_metrics,
)

TOOL_NAMES = (
    "neuralese_encode",
    "neuralese_inspect",
    "neuralese_reconstruct",
    "neuralese_fidelity",
    "neuralese_info",
)

# Keep descriptions explicit about the demo/limitations so an upstream agent
# does not describe latent reconstruction as recovered text.
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "neuralese_encode",
            "description": (
                "Encode text into residual-vector-quantization (RVQ) codes. Returns "
                "one integer per RVQ level per query step, plus latent norms and the "
                "commitment loss. An untrained demo model carries no learned semantics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to encode."},
                    "max_length": {
                        "type": "integer",
                        "description": "Optional override for the encoder positional budget.",
                    },
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "neuralese_inspect",
            "description": (
                "Inspect RVQ codes: per-level vector norms, nearest-other-code "
                "distance, codebook coverage, entropy, and level contribution norms. "
                "Pass either text or a flat comma-separated code list."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Encode this text, then inspect it."},
                    "codes": {
                        "type": "string",
                        "description": "Comma-separated codes, one per level per step.",
                    },
                    "max_length": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "neuralese_reconstruct",
            "description": (
                "Decode RVQ codes back into a continuous latent (latent-space "
                "reconstruction). This repository does not ship a text decoder, so do "
                "not describe the result as recovered text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Encode this text, then reconstruct."},
                    "codes": {
                        "type": "string",
                        "description": "Comma-separated codes, one per level per step.",
                    },
                    "max_length": {"type": "integer"},
                    "include_latent": {
                        "type": "boolean",
                        "description": "Include the raw latent vectors in the response (default true).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "neuralese_fidelity",
            "description": (
                "Measure latent-space reconstruction fidelity (MSE, cosine, relative "
                "L2, variance explained) and per-level codebook usage for text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to encode and score."},
                    "max_length": {"type": "integer"},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "neuralese_info",
            "description": (
                "Return model, tokenizer, quantizer, and bandwidth configuration. "
                "Use this first to check whether the harness is using a checkpoint or "
                "the untrained demo model."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def tool_schemas(fmt: str = "openai") -> Dict[str, Any]:
    """Return tool definitions in an OpenAI-, MCP-, or generic JSON-friendly form."""
    if fmt not in {"openai", "mcp", "json"}:
        raise NeuraleseError("schema format must be one of: openai, mcp, json")
    if fmt == "openai":
        tools = TOOL_SCHEMAS
    else:
        tools = [
            {
                "name": schema["function"]["name"],
                "description": schema["function"]["description"],
                "inputSchema": schema["function"]["parameters"],
            }
            for schema in TOOL_SCHEMAS
        ]
    return {"schema_version": SCHEMA_VERSION, "format": fmt, "tools": tools}


def _clean_arguments(name: str, arguments: Optional[Dict[str, Any]], allowed: set[str]) -> Dict[str, Any]:
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise NeuraleseError(f"{name} expects a JSON object of arguments.")
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise NeuraleseError(
            f"{name} got unknown argument(s): {', '.join(unknown)}. "
            f"Allowed: {', '.join(sorted(allowed))}."
        )
    return arguments


class NeuraleseTool:
    """Lazy, JSON-first wrapper around the real encoder and RVQ path.

    Example::

        tool = NeuraleseTool(tokenizer="bytes")
        result = tool.call("neuralese_encode", {"text": "Agents exchange latents."})
        print(result["codes"])

    The model is loaded on first use, so importing this module is cheap.
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        tokenizer: Optional[str] = None,
        device: str = "auto",
        seed: int = 0,
        config_path: Optional[str] = None,
        calibrate: bool = True,
    ):
        self._checkpoint = str(checkpoint) if checkpoint else None
        self._tokenizer = str(tokenizer) if tokenizer else None
        self._device = device
        self._seed = int(seed)
        self._config_path = str(config_path) if config_path else None
        self._calibrate = bool(calibrate)
        self._bundle = None
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def _load(self):
        with self._lock:
            if self._bundle is None:
                self._bundle = load_or_build(
                    checkpoint=self._checkpoint,
                    tokenizer_path=self._tokenizer,
                    device=self._device,
                    seed=self._seed,
                    config_path=self._config_path,
                    calibrate=self._calibrate,
                )
        return self._bundle

    @property
    def loaded(self) -> bool:
        return self._bundle is not None

    # -- operations --------------------------------------------------------

    def encode(self, text: str, max_length: Optional[int] = None) -> Dict[str, Any]:
        model, config, tokenizer_info, meta = self._load()
        result = encode_text(
            model,
            config,
            tokenizer_info,
            text,
            device=meta.get("device", self._device),
            max_length=max_length,
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "neuralese_encode",
            "model": model_info(config, tokenizer_info, meta),
            "result": encoding_summary(result),
        }

    def inspect(
        self,
        text: Optional[str] = None,
        codes: Optional[str] = None,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        model, config, tokenizer_info, meta = self._load()
        if (text is None) == (codes is None):
            raise NeuraleseError("neuralese_inspect needs exactly one of text or codes.")
        if text is not None:
            result = encode_text(
                model,
                config,
                tokenizer_info,
                text,
                device=meta.get("device", self._device),
                max_length=max_length,
            )
            code_tensor = result.codes[0]
            source = "text"
        else:
            code_tensor = parse_codes(codes, config.num_quantizers, config.codebook_size)
            source = "codes"
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "neuralese_inspect",
            "model": model_info(config, tokenizer_info, meta),
            "source": source,
            "codes": code_tensor.tolist(),
            "inspection": inspect_codes(model, code_tensor),
        }

    def reconstruct(
        self,
        text: Optional[str] = None,
        codes: Optional[str] = None,
        max_length: Optional[int] = None,
        include_latent: bool = True,
    ) -> Dict[str, Any]:
        model, config, tokenizer_info, meta = self._load()
        if (text is None) == (codes is None):
            raise NeuraleseError("neuralese_reconstruct needs exactly one of text or codes.")
        metrics = None
        if text is not None:
            result = encode_text(
                model,
                config,
                tokenizer_info,
                text,
                device=meta.get("device", self._device),
                max_length=max_length,
            )
            code_tensor = result.codes[0]
            decoded = decode_codes(model, code_tensor)
            metrics = reconstruction_metrics(result.compressed, decoded, result.valid_mask)
            source = "text"
        else:
            code_tensor = parse_codes(codes, config.num_quantizers, config.codebook_size)
            decoded = decode_codes(model, code_tensor)
            source = "codes"
        latent = decoded[0]
        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool": "neuralese_reconstruct",
            "model": model_info(config, tokenizer_info, meta),
            "source": source,
            "codes": code_tensor.tolist(),
            "codes_shape": list(code_tensor.shape),
            "latent_shape": list(latent.shape),
            "mean_latent_norm": float(latent.norm(dim=-1).mean().item()),
            "level_contribution_norms": level_contribution_norms(model, code_tensor),
            "metrics": metrics,
            "note": "Latent-space reconstruction only; no text decoder is shipped.",
        }
        if include_latent:
            payload["latent"] = latent.tolist()
        return payload

    def fidelity(self, text: str, max_length: Optional[int] = None) -> Dict[str, Any]:
        model, config, tokenizer_info, meta = self._load()
        result = encode_text(
            model,
            config,
            tokenizer_info,
            text,
            device=meta.get("device", self._device),
            max_length=max_length,
        )
        decoded = decode_codes(model, result.codes[0])
        metrics = reconstruction_metrics(result.compressed, decoded, result.valid_mask)
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "neuralese_fidelity",
            "model": model_info(config, tokenizer_info, meta),
            "text": result.text,
            "content_tokens": result.content_tokens,
            "query_steps": int(result.codes.shape[1]),
            "codes": result.codes[0].tolist(),
            "metrics": metrics,
            "usage": codebook_usage(result.codes[0], config.codebook_size),
            "commitment_loss": result.commitment_loss,
            "note": "Fidelity is latent-space; no text decoder is shipped.",
        }

    def info(self) -> Dict[str, Any]:
        model, config, tokenizer_info, meta = self._load()
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "neuralese_info",
            "model": model_info(config, tokenizer_info, meta),
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            "config": config.to_dict(),
            "quantizer": quantizer_stats(model, config),
            "metadata": meta,
        }

    # -- dispatch ----------------------------------------------------------

    def call(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Call a tool by name with a JSON-style argument dictionary."""
        normalized = name[10:] if name.startswith("neuralese.") else name
        if not normalized.startswith("neuralese_"):
            normalized = f"neuralese_{normalized}"
        if normalized == "neuralese_encode":
            args = _clean_arguments(normalized, arguments, {"text", "max_length"})
            return self.encode(**args)
        if normalized == "neuralese_inspect":
            args = _clean_arguments(normalized, arguments, {"text", "codes", "max_length"})
            return self.inspect(**args)
        if normalized == "neuralese_reconstruct":
            args = _clean_arguments(
                normalized, arguments, {"text", "codes", "max_length", "include_latent"}
            )
            return self.reconstruct(**args)
        if normalized == "neuralese_fidelity":
            args = _clean_arguments(normalized, arguments, {"text", "max_length"})
            return self.fidelity(**args)
        if normalized == "neuralese_info":
            args = _clean_arguments(normalized, arguments, set())
            return self.info()
        raise NeuraleseError(
            f"Unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}."
        )

    def call_json(self, name: str, arguments_json: str) -> str:
        """Convenience for CLI / subprocess adapters."""
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except json.JSONDecodeError as exc:
            raise NeuraleseError(f"Arguments are not valid JSON: {exc}") from exc
        return json.dumps(self.call(name, arguments), default=str)
