"""
Neuralese CLI — inspect and reconstruct latent codebook representations.

By default this builds a small, deterministic, *untrained* IdeaEncoder + IdeaRVQ
model so the command is runnable immediately. Pass ``--checkpoint`` to drive a
trained checkpoint through the same real RVQ path. The command never falls back
to the old hash-based demo encoder.

Examples
--------
    neuralese encode "The model reasons in residual space."
    neuralese encode "..." --checkpoint runs/demo.pt --json
    neuralese inspect --codes 42,17,8,5
    neuralese reconstruct --text "latent reconstruction" --output /tmp/latent.pt
    neuralese fidelity --text "example sequence"
    neuralese checkpoint --output /tmp/neuralese_demo.pt
    neuralese schema --json
    neuralese call neuralese_encode --arguments '{"text": "hello"}'
    neuralese skill --copy-to .opencode/skill/neuralese
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .runtime import (
    SCHEMA_VERSION,
    NeuraleseError,
    build_demo_bundle,
    codebook_usage,
    decode_codes,
    encode_text,
    encoding_summary,
    format_table,
    inspect_codes,
    json_default,
    level_contribution_norms,
    load_or_build,
    model_info,
    parse_codes,
    quantizer_stats,
    reconstruction_metrics,
    save_checkpoint,
)

LOGGER = logging.getLogger("neuralese")


# ---------------------------------------------------------------------------
# Shared argparse / reporting helpers
# ---------------------------------------------------------------------------


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a Neuralese checkpoint. Omit to use the deterministic dummy model.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON NeuraleseConfig (needed for some raw state_dict checkpoints).",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="HF tokenizer directory, or 'bytes' for the dependency-free fallback.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto, cpu, cuda, cuda:0, ... (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for the dummy model (default: 0).")
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Override the encoder positional budget for this run.",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Do not data-initialize the dummy codebooks from calibration text.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable JSON instead of a human report.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0, help="Increase log verbosity.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only log errors.")
    return parser


def _configure_logging(args: argparse.Namespace) -> None:
    if getattr(args, "quiet", False):
        level = logging.ERROR
    elif getattr(args, "verbose", 0) >= 2:
        level = logging.DEBUG
    else:
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="neuralese: %(levelname)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _truncate(text: str, width: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _header(config, tokenizer_info, meta: Dict[str, Any]) -> str:
    source = "checkpoint" if meta.get("source") == "checkpoint" else "dummy (untrained)"
    calibrated = "calibrated" if meta.get("calibrated") else "uncalibrated"
    return (
        f"Model: {source} [{calibrated}] | device={meta.get('device')} | "
        f"vocab={config.vocab_size} | RVQ={config.num_quantizers}x{config.codebook_size} | "
        f"compression=1:{config.compress_ratio} | tokenizer={Path(tokenizer_info.source).name}"
    )


def _load(args: argparse.Namespace):
    model, config, tokenizer_info, meta = load_or_build(
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device,
        seed=args.seed,
        config_path=args.config,
        calibrate=not args.no_calibration,
    )
    if meta.get("source") != "checkpoint":
        LOGGER.warning(
            "No checkpoint supplied. Using a seeded, untrained dummy model: the codes "
            "are real RVQ outputs from IdeaRVQ, but they carry no learned semantics. "
            "Create one with `neuralese checkpoint --output demo.pt`."
        )
    return model, config, tokenizer_info, meta


def _envelope(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap every JSON response in a stable, versioned envelope."""
    if "schema_version" in payload:
        return payload
    return {"schema_version": SCHEMA_VERSION, **payload}


def _emit(payload: Dict[str, Any], human_lines: Sequence[str], as_json: bool) -> None:
    if as_json:
        print(json.dumps(_envelope(payload), indent=2, default=json_default))
    else:
        print("\n".join(human_lines))


def _write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path = Path(path).expanduser()
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_envelope(payload), indent=2, default=json_default),
        encoding="utf-8",
    )
    return path


def _format_codes(codes: List[List[int]]) -> List[str]:
    lines = []
    for step, row in enumerate(codes):
        rendered = ", ".join("--" if code < 0 else f"{code:4d}" for code in row)
        lines.append(f"  step {step:02d}: {rendered}")
    return lines


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_encode(args: argparse.Namespace) -> int:
    model, config, tokenizer_info, meta = _load(args)
    result = encode_text(
        model,
        config,
        tokenizer_info,
        args.text,
        device=meta.get("device", args.device),
        max_length=args.max_length,
    )
    summary = encoding_summary(result)
    info = model_info(config, tokenizer_info, meta)
    payload = {"command": "encode", "model": info, "result": summary}

    flat: List[int] = [int(code) for row in summary["codes"] for code in row]
    if args.flat:
        payload["flat_codes"] = flat

    if args.output:
        _write_json(args.output, payload)

    human = [
        _header(config, tokenizer_info, meta),
        f'Text: "{_truncate(result.text)}"',
        f"Tokens: {result.content_tokens} content token(s) -> {result.seq_len} encoder token(s); "
        f"{summary['query_steps']} query step(s)",
    ]
    if result.truncated:
        human.append("Note: input was truncated to fit the encoder positional budget.")
    human.extend(_format_codes(summary["codes"]))
    human.append(
        f"Commitment loss: {summary['commitment_loss']:.6f} | "
        f"mean latent norm: {summary['mean_latent_norm']:.4f} | "
        f"mean quantized norm: {summary['mean_quantized_norm']:.4f}"
    )
    if args.flat:
        human.append("Flat codes: " + ",".join(str(code) for code in flat))
    if args.output:
        human.append(f"Saved JSON -> {Path(args.output).expanduser()}")
    _emit(payload, human, args.json_output)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    model, config, tokenizer_info, meta = _load(args)
    info = model_info(config, tokenizer_info, meta)

    if args.text is not None:
        result = encode_text(
            model,
            config,
            tokenizer_info,
            args.text,
            device=meta.get("device", args.device),
            max_length=args.max_length,
        )
        codes = result.codes[0]
        source = f'text "{_truncate(result.text, 60)}"'
    else:
        codes = parse_codes(args.codes, config.num_quantizers, config.codebook_size)
        source = "--codes"

    inspection = inspect_codes(model, codes)
    payload = {
        "command": "inspect",
        "model": info,
        "source": source,
        "codes": codes.tolist(),
        "inspection": inspection,
    }
    if args.output:
        _write_json(args.output, payload)

    rows = []
    for row in inspection["rows"]:
        if row.get("padding"):
            rows.append(
                {
                    "step": row["step"],
                    "level": row["level"],
                    "code": "--",
                    "norm": "--",
                    "nearest_other": "--",
                }
            )
        else:
            rows.append(
                {
                    "step": row["step"],
                    "level": row["level"],
                    "code": row["code"],
                    "norm": f"{row['vector_norm']:.3f}",
                    "nearest_other": f"{row['nearest_other_distance']:.3f}",
                }
            )

    human = [
        _header(config, tokenizer_info, meta),
        f"Source: {source} | codes shape: {inspection['shape'][0]} step(s) x "
        f"{inspection['shape'][1]} level(s)",
        format_table(rows, ["step", "level", "code", "norm", "nearest_other"]),
        "Per-level usage:",
    ]
    for usage in inspection["usage"]:
        human.append(
            f"  level {usage['level']}: {usage['unique_codes']}/{usage['codebook_size']} unique "
            f"({usage['coverage'] * 100:.1f}%), entropy={usage['entropy_bits']:.2f} bits, "
            f"perplexity={usage['perplexity']:.2f}"
        )
    human.append(
        "Per-level contribution norms: "
        + ", ".join(f"{value:.3f}" for value in inspection["level_contribution_norms"])
    )
    if args.output:
        human.append(f"Saved JSON -> {Path(args.output).expanduser()}")
    _emit(payload, human, args.json_output)
    return 0


def _save_latent(path: Path, codes, latent, config, meta: Dict[str, Any]) -> Path:
    path = Path(path).expanduser()
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth"}:
        import torch

        torch.save(
            {
                "codes": codes,
                "latent": latent,
                "config": config.to_dict(),
                "metadata": meta,
            },
            path,
        )
    elif suffix == ".npy":
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise NeuraleseError("Saving .npy requires numpy; install numpy or use .pt/.json.") from exc
        np.save(path, latent.detach().cpu().numpy())
    elif suffix == ".json":
        _write_json(path, {"codes": codes.tolist(), "latent": latent.tolist()})
    else:
        raise NeuraleseError(
            f"Unsupported output extension '{suffix or '(none)'}'. Use .pt, .npy, or .json."
        )
    return path


def cmd_reconstruct(args: argparse.Namespace) -> int:
    model, config, tokenizer_info, meta = _load(args)
    info = model_info(config, tokenizer_info, meta)
    metrics = None
    valid_mask = None

    if args.text is not None:
        result = encode_text(
            model,
            config,
            tokenizer_info,
            args.text,
            device=meta.get("device", args.device),
            max_length=args.max_length,
        )
        codes = result.codes[0]
        reference = result.compressed
        valid_mask = result.valid_mask
        source = f'text "{_truncate(result.text, 60)}"'
    else:
        codes = parse_codes(args.codes, config.num_quantizers, config.codebook_size)
        reference = None
        source = "--codes"

    decoded = decode_codes(model, codes)  # (1, steps, D)
    reconstructed = decoded[0]
    if reference is not None:
        metrics = reconstruction_metrics(reference, decoded, valid_mask)

    contributions = level_contribution_norms(model, codes)
    payload: Dict[str, Any] = {
        "command": "reconstruct",
        "model": info,
        "source": source,
        "codes": codes.tolist(),
        "codes_shape": list(codes.shape),
        "latent_shape": list(reconstructed.shape),
        "mean_latent_norm": float(reconstructed.norm(dim=-1).mean().item()),
        "level_contribution_norms": contributions,
        "metrics": metrics,
        "note": "Latent-space reconstruction only; this repository does not ship a text decoder.",
    }
    if args.output:
        saved = _save_latent(Path(args.output), codes, reconstructed, config, meta)
        payload["output"] = str(saved)

    human = [
        _header(config, tokenizer_info, meta),
        f"Source: {source}",
        f"Codes: {codes.shape[0]} step(s) x {codes.shape[1]} level(s) -> "
        f"latent {tuple(reconstructed.shape)}",
        f"Mean latent norm: {payload['mean_latent_norm']:.4f}",
        "Per-level contribution norms: "
        + ", ".join(f"{value:.4f}" for value in contributions),
    ]
    if metrics is not None:
        human.extend(
            [
                "Latent reconstruction fidelity:",
                f"  MSE={metrics['mse']:.6f}  RMSE={metrics['rmse']:.6f}  "
                f"cosine={metrics['cosine_similarity']:.4f}",
                f"  relative L2={metrics['relative_l2']:.4f}  "
                f"variance explained={metrics['variance_explained']:.4f}",
            ]
        )
    human.append(
        "Note: this is a latent-space reconstruction; the text decoder is not implemented."
    )
    if "output" in payload:
        human.append(f"Saved latent -> {payload['output']}")
    _emit(payload, human, args.json_output)
    return 0


def cmd_fidelity(args: argparse.Namespace) -> int:
    model, config, tokenizer_info, meta = _load(args)
    result = encode_text(
        model,
        config,
        tokenizer_info,
        args.text,
        device=meta.get("device", args.device),
        max_length=args.max_length,
    )
    decoded = decode_codes(model, result.codes[0])
    metrics = reconstruction_metrics(result.compressed, decoded, result.valid_mask)
    usage = codebook_usage(result.codes[0], config.codebook_size)
    info = model_info(config, tokenizer_info, meta)
    payload = {
        "command": "fidelity",
        "model": info,
        "text": result.text,
        "content_tokens": result.content_tokens,
        "query_steps": int(result.codes.shape[1]),
        "codes": result.codes[0].tolist(),
        "metrics": metrics,
        "usage": usage,
        "commitment_loss": result.commitment_loss,
        "note": "Fidelity is measured in latent space; no text decoder is shipped.",
    }
    if args.output:
        _write_json(args.output, payload)

    human = [
        _header(config, tokenizer_info, meta),
        f'Text: "{_truncate(result.text)}"',
        f"Query steps: {result.codes.shape[1]} | commitment loss: {result.commitment_loss:.6f}",
        "Latent reconstruction fidelity:",
        f"  MSE={metrics['mse']:.6f}  RMSE={metrics['rmse']:.6f}  "
        f"cosine={metrics['cosine_similarity']:.4f}",
        f"  relative L2={metrics['relative_l2']:.4f}  "
        f"variance explained={metrics['variance_explained']:.4f}",
        f"  mean reference norm={metrics['mean_reference_norm']:.4f}  "
        f"mean reconstructed norm={metrics['mean_reconstructed_norm']:.4f}",
        "Codebook usage:",
    ]
    for row in usage:
        human.append(
            f"  level {row['level']}: {row['unique_codes']}/{row['codebook_size']} unique, "
            f"entropy={row['entropy_bits']:.2f} bits, perplexity={row['perplexity']:.2f}"
        )
    human.append("Note: fidelity is latent-space; the text decoder is not implemented.")
    if args.output:
        human.append(f"Saved JSON -> {Path(args.output).expanduser()}")
    _emit(payload, human, args.json_output)
    return 0


def cmd_checkpoint(args: argparse.Namespace) -> int:
    model, config, tokenizer_info, meta = build_demo_bundle(
        tokenizer_path=args.tokenizer,
        device=args.device,
        seed=args.seed,
        calibrate=not args.no_calibration,
    )
    payload_meta = {
        "created_by": "neuralese checkpoint",
        "calibrated": bool(meta.get("calibrated", False)),
        "seed": args.seed,
    }
    saved = save_checkpoint(args.output, model, config, tokenizer_info, payload_meta)
    info = model_info(config, tokenizer_info, meta)
    payload = {
        "command": "checkpoint",
        "output": str(saved),
        "model": info,
        "note": "Demo checkpoint is untrained; train before interpreting codes.",
    }
    human = [
        _header(config, tokenizer_info, meta),
        f"Saved demo checkpoint -> {saved}",
        "This checkpoint is untrained. It exercises the real encode/inspect/reconstruct path; "
        "it does not contain learned semantics.",
        f"Load it with: neuralese encode \"...\" --checkpoint {saved}",
    ]
    _emit(payload, human, args.json_output)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    model, config, tokenizer_info, meta = _load(args)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    stats = quantizer_stats(model, config)

    info = model_info(config, tokenizer_info, meta)
    payload = {
        "command": "info",
        "model": info,
        "parameter_count": int(parameter_count),
        "config": config.to_dict(),
        "quantizer": stats,
        "metadata": meta,
    }
    human = [
        _header(config, tokenizer_info, meta),
        f"Parameters: {parameter_count:,}",
        f"Bandwidth ceiling: {config.bandwidth_bits_per_step:.1f} bits / query step "
        f"({config.num_quantizers} levels x log2({config.codebook_size})).",
        "Quantizer levels:",
    ]
    for row in stats:
        human.append(
            f"  level {row['level']}: mean code norm={row['mean_norm']:.4f}, "
            f"std={row['std']:.4f}, codes with EMA mass={row['codes_with_ema_mass']}"
        )
    human.append(f"Tokenizer: {tokenizer_info.source} (vocab={tokenizer_info.vocab_size})")
    if meta.get("source") != "checkpoint":
        human.append(
            "Model source: dummy (untrained). Use --checkpoint to inspect a trained model."
        )
    matching = {key: payload[key] for key in ("command", "model", "parameter_count", "config", "quantizer", "metadata")}
    _emit(matching, human, args.json_output)
    return 0


# ---------------------------------------------------------------------------
# Parser / entry point
# ---------------------------------------------------------------------------


def cmd_schema(args: argparse.Namespace) -> int:
    from .tool import tool_schemas

    payload = {"command": "schema", **tool_schemas(args.format)}
    if args.output:
        _write_json(args.output, payload)
    if args.json_output:
        _emit(payload, [], True)
    else:
        tools = payload["tools"]
        names = [
            tool.get("function", tool).get("name") for tool in tools
        ]
        human = [
            f"Schema: {payload['schema_version']} | format={payload['format']} | "
            f"{len(tools)} tool(s)",
            *[f"  - {name}" for name in names],
            "Full JSON: neuralese schema --json",
        ]
        if args.output:
            human.append(f"Written to: {Path(args.output).expanduser()}")
        _emit(payload, human, False)
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    from .tool import NeuraleseTool

    try:
        if args.arguments_file:
            raw = Path(args.arguments_file).expanduser().read_text(encoding="utf-8")
        else:
            raw = args.arguments or "{}"
        arguments = json.loads(raw)
    except FileNotFoundError as exc:
        raise NeuraleseError(f"Arguments file not found: {exc.filename}") from exc
    except json.JSONDecodeError as exc:
        raise NeuraleseError(f"--arguments is not valid JSON: {exc}") from exc

    tool = NeuraleseTool(
        checkpoint=args.checkpoint,
        tokenizer=args.tokenizer,
        device=args.device,
        seed=args.seed,
        config_path=args.config,
        calibrate=not args.no_calibration,
    )
    payload = tool.call(args.name, arguments)
    if args.output:
        _write_json(args.output, payload)
    # Tool calls are JSON-first; the human mode intentionally points at --json
    # rather than inventing a second report format.
    _emit(payload, [], True)
    return 0


def cmd_skill(args: argparse.Namespace) -> int:
    from importlib.resources import files

    manifest = files("neuralese").joinpath("skill/SKILL.md")
    if not manifest.is_file():
        raise NeuraleseError(
            "The bundled skill manifest is missing. Reinstall the package or "
            "use a source checkout."
        )
    if args.copy_to:
        destination = Path(args.copy_to).expanduser()
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / "SKILL.md"
        target.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Installed skill manifest -> {target}")
        return 0
    path = str(manifest)
    if args.print_contents:
        print(manifest.read_text(encoding="utf-8"))
    elif args.json_output:
        _emit(
            {"command": "skill", "path": path},
            [],
            True,
        )
    else:
        print(f"Skill manifest: {path}")
        print(f"Install it with: neuralese skill --copy-to .opencode/skill/neuralese")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuralese",
        description=(
            "Externalize residual-stream representations through RVQ codebooks. "
            "Research harness; not a production monitoring system."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Defaults to a deterministic, untrained dummy model. Use --checkpoint for a "
            "trained model. Reconstruction is latent-space only (no text decoder is shipped)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    encode = subparsers.add_parser(
        "encode",
        parents=[_common_parser()],
        help="Encode text into RVQ codes through the real IdeaEncoder -> IdeaRVQ path.",
    )
    encode.add_argument("text", help="Text to encode (quote it if it contains spaces).")
    encode.add_argument("--flat", action="store_true", help="Also print codes as one flat list.")
    encode.add_argument("--output", type=Path, default=None, help="Write the full result as JSON.")
    encode.set_defaults(func=cmd_encode)

    inspect = subparsers.add_parser(
        "inspect",
        parents=[_common_parser()],
        help="Inspect codebook vectors and nearest-other-code distances.",
    )
    source = inspect.add_mutually_exclusive_group(required=True)
    source.add_argument("--codes", help="Comma-separated codes, one per RVQ level per step.")
    source.add_argument("--text", help="Encode this text, then inspect its codes.")
    inspect.add_argument("--output", type=Path, default=None, help="Write the full result as JSON.")
    inspect.set_defaults(func=cmd_inspect)

    reconstruct = subparsers.add_parser(
        "reconstruct",
        parents=[_common_parser()],
        help="Decode RVQ codes into continuous latents (latent-space reconstruction).",
    )
    source = reconstruct.add_mutually_exclusive_group(required=True)
    source.add_argument("--codes", help="Comma-separated codes, one per RVQ level per step.")
    source.add_argument("--text", help="Encode this text, then reconstruct its latent.")
    reconstruct.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save the latent as .pt, .npy, or .json.",
    )
    reconstruct.set_defaults(func=cmd_reconstruct)

    fidelity = subparsers.add_parser(
        "fidelity",
        parents=[_common_parser()],
        help="Encode text and report latent reconstruction fidelity.",
    )
    fidelity.add_argument("--text", required=True, help="Text to encode and reconstruct.")
    fidelity.add_argument("--output", type=Path, default=None, help="Write the full result as JSON.")
    fidelity.set_defaults(func=cmd_fidelity)

    checkpoint = subparsers.add_parser(
        "checkpoint",
        parents=[_common_parser()],
        help="Create an untrained demo checkpoint that the other commands can load.",
    )
    checkpoint.add_argument("--output", type=Path, required=True, help="Destination .pt file.")
    checkpoint.set_defaults(func=cmd_checkpoint)

    info = subparsers.add_parser(
        "info",
        parents=[_common_parser()],
        help="Show model, tokenizer, and quantizer configuration.",
    )
    info.set_defaults(func=cmd_info)

    schema = subparsers.add_parser(
        "schema",
        help="Print the tool schema for external agent harnesses (OpenAI/MCP/JSON).",
    )
    schema.add_argument(
        "--format",
        choices=("openai", "mcp", "json"),
        default="openai",
        help="Schema dialect (default: openai).",
    )
    schema.add_argument("--output", type=Path, default=None, help="Write the schema as JSON.")
    schema.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit the full schema as JSON.",
    )
    schema.set_defaults(func=cmd_schema)

    call = subparsers.add_parser(
        "call",
        parents=[_common_parser()],
        help="Call one tool by name with JSON arguments (the harness-facing surface).",
    )
    call.add_argument(
        "name",
        help="Tool name, e.g. neuralese_encode (a leading 'neuralese.' is accepted).",
    )
    call.add_argument(
        "--arguments",
        default=None,
        help='JSON object of arguments, e.g. \'{"text": "hello"}\'.',
    )
    call.add_argument(
        "--arguments-file",
        type=Path,
        default=None,
        help="Read the JSON argument object from a file.",
    )
    call.add_argument("--output", type=Path, default=None, help="Write the result as JSON.")
    call.set_defaults(func=cmd_call)

    skill = subparsers.add_parser(
        "skill",
        help="Locate or install the agent skill manifest for external harnesses.",
    )
    skill.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Install SKILL.md into this skill directory.",
    )
    skill.add_argument(
        "--print",
        dest="print_contents",
        action="store_true",
        help="Print the manifest contents.",
    )
    skill.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print the manifest path as JSON.",
    )
    skill.set_defaults(func=cmd_skill)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args)
    try:
        return int(args.func(args) or 0)
    except NeuraleseError as exc:
        LOGGER.error("%s", exc)
        return 2
    except FileNotFoundError as exc:
        LOGGER.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        LOGGER.error("Interrupted.")
        return 130
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        if getattr(args, "verbose", 0) >= 2:
            LOGGER.exception("Unexpected failure")
        else:
            LOGGER.error(
                "Unexpected failure: %s (re-run with -vv for a traceback).", exc
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
