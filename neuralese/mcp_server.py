"""Minimal, dependency-free MCP server for the Neuralese tool surface.

The Model Context Protocol (MCP) lets an external agent harness discover and call
tools over JSON-RPC. This module implements the stdio transport directly so the
harness has no extra runtime dependency: if you can run Python, you can expose
Neuralese to an MCP client.

Run it with::

    python -m neuralese.mcp_server --tokenizer bytes

Example client configuration (Claude Desktop, OpenCode, or any MCP client)::

    {
      "mcpServers": {
        "neuralese": {
          "command": "python",
          "args": ["-m", "neuralese.mcp_server", "--tokenizer", "bytes"]
        }
      }
    }

The server only reads text you send it and returns model outputs. It does not
execute code and does not write files. Results are latent-space only; there is
no text decoder, and the bundled demo model is untrained.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Dict, Optional

from . import __version__
from .runtime import SCHEMA_VERSION, NeuraleseError
from .tool import TOOL_NAMES, NeuraleseTool, tool_schemas

LOGGER = logging.getLogger("neuralese.mcp")

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "neuralese"


def _mcp_tools() -> list[Dict[str, Any]]:
    """MCP uses ``inputSchema`` instead of OpenAI's nested ``function`` object."""
    return tool_schemas("mcp")["tools"]


def _text_content(payload: Any) -> Dict[str, Any]:
    text = json.dumps(payload, indent=2, default=str)
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _error_content(message: str) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


class McpServer:
    """JSON-RPC 2.0 handler for the MCP stdio transport."""

    def __init__(self, tool: NeuraleseTool):
        self.tool = tool
        self.initialized = False

    def handle(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}

        # Notifications carry no id and must not receive a response.
        if request_id is None and method and method.startswith("notifications/"):
            if method == "notifications/initialized":
                self.initialized = True
            return None

        try:
            if method == "initialize":
                return self._result(
                    request_id,
                    {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    },
                )
            if method == "ping":
                return self._result(request_id, {})
            if method == "tools/list":
                return self._result(
                    request_id,
                    {"tools": _mcp_tools(), "schemaVersion": SCHEMA_VERSION},
                )
            if method == "tools/call":
                return self._call_tool(request_id, params)
            if method == "resources/list":
                return self._result(request_id, {"resources": []})
            if method == "prompts/list":
                return self._result(request_id, {"prompts": []})
            return self._error(request_id, -32601, f"Method not found: {method}")
        except NeuraleseError as exc:
            LOGGER.error("Neuralese error while handling %s: %s", method, exc)
            return self._error(request_id, -32000, str(exc))
        except Exception as exc:  # pragma: no cover - protocol safety net
            LOGGER.exception("Unexpected failure while handling %s", method)
            return self._error(request_id, -32603, f"Internal error: {exc}")

    def _call_tool(
        self, request_id: Any, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in TOOL_NAMES:
            return self._result(
                request_id,
                _error_content(
                    f"Unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}."
                ),
            )
        try:
            payload = self.tool.call(name, arguments)
        except NeuraleseError as exc:
            return self._result(request_id, _error_content(str(exc)))
        return self._result(request_id, _text_content(payload))

    @staticmethod
    def _result(request_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def serve(self, stdin=None, stdout=None) -> None:
        """Serve newline-delimited JSON-RPC until stdin closes."""
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response = self._error(None, -32700, "Parse error: expected JSON.")
            else:
                response = self.handle(message)
            if response is not None:
                stdout.write(json.dumps(response, default=str) + "\n")
                stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuralese-mcp",
        description="Expose Neuralese as an MCP tool server over stdio.",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint.")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer path, or 'bytes' for the dependency-free fallback.",
    )
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto (default).")
    parser.add_argument("--seed", type=int, default=0, help="Dummy-model seed.")
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip data-aware demo codebook calibration.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="neuralese-mcp: %(levelname)s: %(message)s",
    )
    tool = NeuraleseTool(
        checkpoint=args.checkpoint,
        tokenizer=args.tokenizer,
        device=args.device,
        seed=args.seed,
        calibrate=not args.no_calibrate,
    )
    McpServer(tool).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
