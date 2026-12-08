"""End-to-end CLI tests. These use the byte tokenizer and a tiny dummy model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, timeout: int = 180) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "neuralese.cli", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class CliTests(unittest.TestCase):
    def test_encode_json_is_a_real_rvq_result(self):
        proc = run_cli(
            "encode",
            "The model reasons by passing residual vectors.",
            "--tokenizer",
            "bytes",
            "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["command"], "encode")
        self.assertEqual(payload["model"]["source"], "dummy")
        result = payload["result"]
        self.assertGreater(result["query_steps"], 0)
        self.assertEqual(len(result["codes"]), result["query_steps"])
        flat = [code for row in result["codes"] for code in row]
        self.assertTrue(any(code >= 0 for code in flat), "expected at least one real code")
        self.assertGreaterEqual(min(flat), -1)

    def test_checkpoint_roundtrip_and_reconstruct(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "demo.pt"
            create = run_cli("checkpoint", "--output", str(checkpoint), "--tokenizer", "bytes")
            self.assertEqual(create.returncode, 0, create.stderr)
            self.assertTrue(checkpoint.exists())

            encode = run_cli(
                "encode",
                "Checkpoint roundtrip.",
                "--checkpoint",
                str(checkpoint),
                "--json",
            )
            self.assertEqual(encode.returncode, 0, encode.stderr)
            encoded = json.loads(encode.stdout)
            self.assertEqual(encoded["model"]["source"], "checkpoint")

            latent_path = Path(tmp) / "latent.pt"
            reconstruct = run_cli(
                "reconstruct",
                "--text",
                "Checkpoint roundtrip.",
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(latent_path),
                "--json",
            )
            self.assertEqual(reconstruct.returncode, 0, reconstruct.stderr)
            reconstructed = json.loads(reconstruct.stdout)
            self.assertIsNotNone(reconstructed["metrics"])
            self.assertTrue(latent_path.exists())

    def test_bad_checkpoint_has_clear_error(self):
        proc = run_cli("encode", "hello", "--checkpoint", "/tmp/does-not-exist-neuralese.pt")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Checkpoint not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
