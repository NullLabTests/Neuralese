"""Exercise the MCP server over its real stdio transport.

This is an end-to-end check that an external agent harness can discover and call
Neuralese with no Python imports on the client side.

    python examples/05_mcp_stdio.py
"""

from __future__ import annotations

import json
import subprocess
import sys


def send(process: subprocess.Popen, message: dict) -> dict | None:
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    return json.loads(line) if line.strip() else None


def main() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "neuralese.mcp_server", "--tokenizer", "bytes"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        init = send(process, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None
        print("server:", init["result"]["serverInfo"])

        listed = send(process, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert listed is not None
        print("tools:", [tool["name"] for tool in listed["result"]["tools"]])

        call = send(
            process,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "neuralese_encode",
                    "arguments": {"text": "Continuous latents are a tool interface."},
                },
            },
        )
        assert call is not None
        assert call["result"]["isError"] is False
        payload = json.loads(call["result"]["content"][0]["text"])
        print("encoded steps:", payload["result"]["query_steps"])
        print("first codes:", payload["result"]["codes"][:3])
    finally:
        process.stdin.close()
        process.wait(timeout=30)


if __name__ == "__main__":
    main()
