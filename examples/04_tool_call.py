"""Use Neuralese as a tool from Python.

This is the harness-facing API. It is deliberately small: build one tool object,
call operations by name, get JSON-serializable results.

Run from the repository root after `pip install -e .`:

    python examples/04_tool_call.py
"""

from __future__ import annotations

import json

from neuralese.tool import NeuraleseTool, tool_schemas


def main() -> None:
    # `--tokenizer bytes` keeps the example dependency-free. Omit it to use the
    # bundled GPT-2 tokenizer.
    tool = NeuraleseTool(tokenizer="bytes")

    print("Available tools:", ", ".join(t["function"]["name"] for t in tool_schemas()["tools"]))

    text = "Agents can exchange continuous hidden states instead of writing every step as text."
    encoded = tool.call("neuralese_encode", {"text": text})
    result = encoded["result"]
    print(f"\nmodel: {encoded['model']['source']} | steps: {result['query_steps']} | levels: {result['num_quantizers']}")
    print("first codes:", result["codes"][:5])

    fidelity = tool.call("neuralese_fidelity", {"text": text})
    metrics = fidelity["metrics"]
    print(
        "latent fidelity:"
        f" cosine={metrics['cosine_similarity']:.3f}"
        f" variance_explained={metrics['variance_explained']:.3f}"
    )

    reconstructed = tool.call(
        "neuralese_reconstruct",
        {"codes": ",".join(str(c) for row in result["codes"] for c in row)},
    )
    print("decoded latent shape:", reconstructed["latent_shape"])
    print("note:", reconstructed["note"])

    # Every result is JSON-serializable, so it can cross a process boundary.
    print("\nenvelope:", json.dumps({"schema_version": encoded["schema_version"]}))


if __name__ == "__main__":
    main()
