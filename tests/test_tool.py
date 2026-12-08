"""Tests for the harness-facing tool surface: Python API, CLI, and MCP."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from neuralese.cli import main as cli_main
from neuralese.mcp_server import McpServer
from neuralese.runtime import NeuraleseError
from neuralese.tool import TOOL_NAMES, NeuraleseTool, tool_schemas


class ToolSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tool = NeuraleseTool(tokenizer="bytes")

    def test_schema_exposes_every_tool(self) -> None:
        for fmt in ("openai", "mcp", "json"):
            schema = tool_schemas(fmt)
            self.assertEqual(schema["schema_version"], "neuralese.tool.v1")
            names = [tool.get("function", tool)["name"] for tool in schema["tools"]]
            self.assertEqual(tuple(names), TOOL_NAMES)

    def test_encode_returns_versioned_json(self) -> None:
        payload = self.tool.call("neuralese_encode", {"text": "latent channel"})
        self.assertEqual(payload["schema_version"], "neuralese.tool.v1")
        self.assertEqual(payload["tool"], "neuralese_encode")
        self.assertGreaterEqual(payload["result"]["query_steps"], 1)
        self.assertEqual(
            len(payload["result"]["codes"][0]), payload["model"]["num_quantizers"]
        )

    def test_call_accepts_prefixed_and_plain_names(self) -> None:
        plain = self.tool.call("info", {})
        prefixed = self.tool.call("neuralese.info", {})
        self.assertEqual(plain["tool"], prefixed["tool"])

    def test_unknown_tool_and_argument_are_clear_errors(self) -> None:
        with self.assertRaises(NeuraleseError) as unknown:
            self.tool.call("neuralese_nope", {})
        self.assertIn("Available", str(unknown.exception))

        with self.assertRaises(NeuraleseError) as extra:
            self.tool.call("neuralese_info", {"text": "not allowed"})
        self.assertIn("unknown argument", str(extra.exception))

    def test_reconstruct_from_codes_is_latent_only(self) -> None:
        encoded = self.tool.call("neuralese_encode", {"text": "round trip"})
        flat = ",".join(str(code) for row in encoded["result"]["codes"] for code in row)
        decoded = self.tool.call(
            "neuralese_reconstruct", {"codes": flat, "include_latent": False}
        )
        self.assertNotIn("latent", decoded)
        self.assertIn("no text decoder", decoded["note"])
        self.assertEqual(decoded["source"], "codes")

    def test_cli_call_emits_versioned_json(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli_main(
                [
                    "call",
                    "neuralese_fidelity",
                    "--tokenizer",
                    "bytes",
                    "--arguments",
                    '{"text": "fidelity through the cli"}',
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["schema_version"], "neuralese.tool.v1")
        self.assertEqual(payload["tool"], "neuralese_fidelity")
        self.assertIn("metrics", payload)


class McpProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = McpServer(NeuraleseTool(tokenizer="bytes"))

    def test_initialize_and_tools_list(self) -> None:
        init = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")

        listed = self.server.handle(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        names = [tool["name"] for tool in listed["result"]["tools"]]
        self.assertEqual(tuple(names), TOOL_NAMES)

    def test_notification_gets_no_response(self) -> None:
        response = self.server.handle(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        self.assertIsNone(response)

    def test_tool_call_returns_text_content(self) -> None:
        response = self.server.handle(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "neuralese_encode",
                    "arguments": {"text": "over stdio"},
                },
            }
        )
        self.assertFalse(response["result"]["isError"])
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(payload["tool"], "neuralese_encode")

    def test_unknown_method_is_an_error(self) -> None:
        response = self.server.handle(
            {"jsonrpc": "2.0", "id": 4, "method": "does/not/exist"}
        )
        self.assertEqual(response["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
