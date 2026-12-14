"""
Offline unit tests for `llm_provider.py` using mocked HTTP responses.
Does not require a live Ollama server.
"""

from __future__ import annotations

import json
import socket
import sys
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "reproduction" / "src"
sys.path.insert(0, str(SRC_DIR))

from llm_provider import (  # noqa: E402
    GenerationConfig,
    OllamaConnectionError,
    OllamaMalformedResponseError,
    OllamaModelNotFoundError,
    OllamaProvider,
    OllamaTimeoutError,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class TestOllamaProvider(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = OllamaProvider(base_url="http://localhost:11434", timeout_sec=10.0)
        self.cfg = GenerationConfig(model_name="qwen3:4b", temperature=0.0, max_output_tokens=1024)

    def test_01_successful_generation_parsing(self) -> None:
        tags_resp = json.dumps(
            {"models": [{"name": "qwen3:4b", "digest": "sha256:abc123", "size": 2500000000}]}
        ).encode("utf-8")
        gen_resp = json.dumps(
            {
                "model": "qwen3:4b",
                "message": {
                    "role": "assistant",
                    "content": "Under Section 438 CrPC, anticipatory bail may be sought.",
                    "thinking": "Private reasoning trace that must not be exported.",
                },
                "done_reason": "stop",
                "prompt_eval_count": 120,
                "eval_count": 20,
            }
        ).encode("utf-8")

        with patch("urllib.request.urlopen", side_effect=[_FakeHTTPResponse(tags_resp), _FakeHTTPResponse(gen_resp)]):
            res = self.provider.generate("Prompt text", self.cfg)
            self.assertEqual(res.text, "Under Section 438 CrPC, anticipatory bail may be sought.")
            self.assertNotIn("Private reasoning", res.text)
            self.assertTrue(res.thinking_present)
            self.assertEqual(res.model_name, "qwen3:4b")
            self.assertEqual(res.model_digest, "sha256:abc123")
            self.assertEqual(res.done_reason, "stop")

    def test_02_model_unavailable(self) -> None:
        tags_resp = json.dumps(
            {"models": [{"name": "qwen2.5:3b", "digest": "sha256:other"}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(tags_resp)):
            with self.assertRaises(OllamaModelNotFoundError):
                self.provider.generate("Prompt", self.cfg)

    def test_03_service_unavailable(self) -> None:
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            with self.assertRaises(OllamaConnectionError):
                self.provider.generate("Prompt", self.cfg)

    def test_04_timeout_handling(self) -> None:
        with patch("urllib.request.urlopen", side_effect=socket.timeout("timed out")):
            with self.assertRaises(OllamaTimeoutError):
                self.provider.generate("Prompt", self.cfg)

    def test_05_malformed_response_handling(self) -> None:
        tags_resp = json.dumps({"models": [{"name": "qwen3:4b", "digest": "sha256:abc"}]}).encode("utf-8")
        bad_json = b"not-json{"
        with patch("urllib.request.urlopen", side_effect=[_FakeHTTPResponse(tags_resp), _FakeHTTPResponse(bad_json)]):
            with self.assertRaises(OllamaMalformedResponseError):
                self.provider.generate("Prompt", self.cfg)

    def test_06_empty_generated_answer_rejected(self) -> None:
        tags_resp = json.dumps({"models": [{"name": "qwen3:4b", "digest": "sha256:abc"}]}).encode("utf-8")
        empty_resp = json.dumps(
            {"model": "qwen3:4b", "message": {"role": "assistant", "content": "   "}}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", side_effect=[_FakeHTTPResponse(tags_resp), _FakeHTTPResponse(empty_resp)]):
            with self.assertRaises(OllamaMalformedResponseError):
                self.provider.generate("Prompt", self.cfg)


if __name__ == "__main__":
    unittest.main()
