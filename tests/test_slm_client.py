import io
import json
import os
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from icarus.config import IcarusConfig
from icarus.slm_client import OpenAICompatibleSLMClient


class _FakeHTTPResponse:
    def __init__(self, body: str, status: int = 200) -> None:
        self._body = body.encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def __iter__(self):
        return iter(self._body.splitlines(keepends=True))


class TestIcarusConfig(unittest.TestCase):
    def test_check_repetition_defaults_off_and_opts_in_via_env(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg_default = IcarusConfig()
        self.assertFalse(cfg_default.check_repetition)

        with mock.patch.dict(os.environ, {"ICARUS_CHECK_REPETITION": "1"}, clear=True):
            cfg_opt_in = IcarusConfig()
        self.assertTrue(cfg_opt_in.check_repetition)

    def test_reads_environment_overrides(self):
        env = {
            "SIMULACRA_PATH": "/tmp/custom-simulacra",
            "ICARUS_SLM_BASE_URL": "http://127.0.0.1:9999/v1",
            "ICARUS_SLM_MODEL": "icarus-test-3b",
            "ICARUS_SLM_API_KEY": "secret-key",
            "ICARUS_TEMPERATURE": "0.5",
            "ICARUS_MAX_TOKENS": "512",
            "ICARUS_TIMEOUT_SECONDS": "30",
            "ICARUS_COMPACT_REQUEST": "0",
            "ICARUS_SPLIT_CACHE": "1",
            "ICARUS_STREAMING": "0",
            "ICARUS_USE_GRAMMAR": "1",
            "ICARUS_CHECK_REPETITION": "1",
            "ICARUS_MAX_RETRIES": "4",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = IcarusConfig()
        self.assertEqual(cfg.simulacra_path, Path("/tmp/custom-simulacra").resolve())
        self.assertEqual(cfg.slm_base_url, "http://127.0.0.1:9999/v1")
        self.assertEqual(cfg.slm_model, "icarus-test-3b")
        self.assertEqual(cfg.slm_api_key, "secret-key")
        self.assertEqual(cfg.temperature, 0.5)
        self.assertEqual(cfg.max_tokens, 512)
        self.assertEqual(cfg.timeout_seconds, 30.0)
        self.assertFalse(cfg.compact_request)
        self.assertTrue(cfg.split_cache)
        self.assertFalse(cfg.streaming)
        self.assertTrue(cfg.use_grammar)
        self.assertTrue(cfg.check_repetition)
        self.assertEqual(cfg.max_retries, 4)


class TestSLMClient(unittest.TestCase):
    def test_streaming_completion_collects_sse_deltas_and_calls_callback(self):
        events = [
            'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse("".join(events))

        pieces = []
        client = OpenAICompatibleSLMClient("http://127.0.0.1:8080/v1", "icarus-3b")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.chat_completion(
                [{"role": "user", "content": "hi"}], stream=True, on_delta=pieces.append
            )

        self.assertEqual(out, "hello world")
        self.assertEqual(pieces, ["hello ", "world"])
        self.assertTrue(captured["payload"]["stream"])

    def test_chat_completion_sends_grammar_cache_prompt_and_auth(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": '{"id":"evt_1"}'}}]})
            )

        client = OpenAICompatibleSLMClient(
            "http://127.0.0.1:8080/v1/",
            "icarus-3b",
            api_key="tok123",
            timeout_seconds=45.0,
            retry_backoff_seconds=0.0,
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.chat_completion(
                [{"role": "user", "content": "hi"}],
                temperature=0.4,
                max_tokens=256,
                grammar="root ::= \"ok\"",
                cache_prompt=True,
                stream=False,
                frequency_penalty=0.4,
                presence_penalty=0.3,
            )

        self.assertEqual(out, '{"id":"evt_1"}')
        self.assertEqual(captured["url"], "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer tok123")
        self.assertEqual(captured["payload"]["grammar"], 'root ::= "ok"')
        self.assertTrue(captured["payload"]["cache_prompt"])
        self.assertEqual(captured["payload"]["frequency_penalty"], 0.4)
        self.assertEqual(captured["payload"]["presence_penalty"], 0.3)
        self.assertEqual(captured["timeout"], 45.0)

    def test_retries_transient_http_503_and_succeeds(self):
        attempts = {"count": 0}

        def fake_urlopen(req, timeout=None):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"loading model")
                )
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": '{"id":"evt_2"}'}}]})
            )

        client = OpenAICompatibleSLMClient(
            "http://127.0.0.1:8080/v1",
            "icarus-3b",
            http_retries=2,
            retry_backoff_seconds=0.0,
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.chat_completion([{"role": "user", "content": "hi"}], stream=False)

        self.assertEqual(out, '{"id":"evt_2"}')
        self.assertEqual(attempts["count"], 2)

    def test_does_not_retry_http_400(self):
        attempts = {"count": 0}

        def fake_urlopen(req, timeout=None):
            attempts["count"] += 1
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad payload")
            )

        client = OpenAICompatibleSLMClient(
            "http://127.0.0.1:8080/v1",
            "icarus-3b",
            http_retries=2,
            retry_backoff_seconds=0.0,
        )
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(RuntimeError) as ctx:
                client.chat_completion([{"role": "user", "content": "hi"}], stream=False)

        self.assertIn("SLM HTTP 400", str(ctx.exception))
        self.assertEqual(attempts["count"], 1)

    def test_raises_on_invalid_json_or_missing_choices(self):
        client = OpenAICompatibleSLMClient(
            "http://127.0.0.1:8080/v1",
            "icarus-3b",
            http_retries=0,
            retry_backoff_seconds=0.0,
        )
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse("not-json")):
            with self.assertRaises(RuntimeError) as ctx:
                client.chat_completion([{"role": "user", "content": "hi"}], stream=False)
        self.assertIn("invalid JSON", str(ctx.exception))

        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse('{"choices": []}')):
            with self.assertRaises(RuntimeError) as ctx2:
                client.chat_completion([{"role": "user", "content": "hi"}], stream=False)
        self.assertIn("no choices", str(ctx2.exception))

    def test_health_check_falls_back_from_health_to_models(self):
        seen_urls = []

        def fake_urlopen(req, timeout=None):
            seen_urls.append(req.full_url)
            if req.full_url.endswith("/health"):
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))
            return _FakeHTTPResponse('{"data": []}', status=200)

        client = OpenAICompatibleSLMClient("http://127.0.0.1:1234/v1", "icarus-3b")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertTrue(client.health_check())
        self.assertEqual(
            seen_urls,
            ["http://127.0.0.1:1234/health", "http://127.0.0.1:1234/v1/models"],
        )

    def test_health_check_returns_false_when_unreachable(self):
        client = OpenAICompatibleSLMClient("http://127.0.0.1:1234/v1", "icarus-3b")
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            self.assertFalse(client.health_check())


if __name__ == "__main__":
    unittest.main()
