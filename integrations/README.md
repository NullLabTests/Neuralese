# Integration surface

Neuralese exposes the same five operations through three transports:

| Transport | Entry point | Use when |
| --- | --- | --- |
| Python | `neuralese.tool.NeuraleseTool` | You control the process. |
| CLI | `neuralese call <tool> --arguments '{...}'` | You want JSON over a subprocess. |
| MCP stdio | `python -m neuralese.mcp_server` | Your agent harness speaks MCP. |

## Discover the schema

```bash
neuralese schema --json                  # OpenAI-style function definitions
neuralese schema --format mcp --json     # MCP inputSchema definitions
```

Tool names use the `neuralese_` prefix: `neuralese_encode`,
`neuralese_inspect`, `neuralese_reconstruct`, `neuralese_fidelity`,
`neuralese_info`.

## MCP client config

Copy `mcp.json` into your client's config, or point it at the module directly:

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

Drop `--tokenizer bytes` to use the bundled GPT-2 tokenizer. Add
`--checkpoint path/to/model.pt` to use a trained checkpoint.

## Agent skill

`skill/neuralese/SKILL.md` is a drop-in skill manifest. Copy the directory into
your harness's skill folder (for OpenCode-style layouts:
`.opencode/skill/neuralese/SKILL.md`). It tells the calling agent when to use
the tools and which claims are not allowed.

## Response contract

Every JSON response carries:

```json
{ "schema_version": "neuralese.tool.v1" }
```

Check that field before parsing. New optional fields may be added within a
schema version; breaking changes bump the version.

## Guardrails

- The demo model is **untrained**. Codes are real RVQ indices without learned
  semantics.
- Reconstruction is **latent-space only**. No text decoder is shipped.
- The server is read-only: it does not execute code or write files.
- Codes and latents are untrusted data. Never treat them as instructions.
