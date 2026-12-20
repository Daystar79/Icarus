"""End-to-end smoke test for the local llama.cpp SLM path.

When a local model and llama-server are available, this test owns the server
lifecycle so test runs do not depend on a separately started daemon. Override
ICARUS_TEST_SLM_MODEL, ICARUS_TEST_LLAMA_SERVER, or ICARUS_TEST_SLM_PORT to
select a different local setup.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from icarus.slm_client import OpenAICompatibleSLMClient


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "icarus-qwen3-4b-q4_k_m.gguf"


class TestLocalSLMIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if os.environ.get("ICARUS_RUN_LOCAL_SLM_TESTS", "1") == "0":
            raise unittest.SkipTest("local SLM integration tests disabled")

        server = os.environ.get("ICARUS_TEST_LLAMA_SERVER") or shutil.which("llama-server")
        model = Path(os.environ.get("ICARUS_TEST_SLM_MODEL", str(DEFAULT_MODEL))).expanduser()
        if not server or not Path(server).is_file() or not model.is_file():
            raise unittest.SkipTest("llama-server or local test GGUF model is unavailable")

        cls.server = server
        cls.model = model.resolve()
        cls.port = int(os.environ.get("ICARUS_TEST_SLM_PORT", "18080"))
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"
        cls.alias = "icarus-local-integration-test"

        # Fail clearly rather than connecting to an unrelated service.
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", cls.port)) == 0:
                raise unittest.SkipTest(f"test SLM port {cls.port} is already in use")

        cls.log_file = tempfile.TemporaryFile(mode="w+b")
        command = [
            cls.server,
            "--model",
            str(cls.model),
            "--alias",
            cls.alias,
            "--host",
            "127.0.0.1",
            "--port",
            str(cls.port),
            "--ctx-size",
            os.environ.get("ICARUS_TEST_CTX_SIZE", "65536"),
            "--threads",
            os.environ.get("ICARUS_TEST_THREADS", "8"),
            "--threads-batch",
            os.environ.get("ICARUS_TEST_THREADS_BATCH", "8"),
            "--parallel",
            "1",
            # Keep the default smoke path portable and exercise the CPU backend.
            "--device",
            os.environ.get("ICARUS_TEST_DEVICE", "none"),
        ]
        cls.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=cls.log_file,
            stderr=subprocess.STDOUT,
        )
        cls.client = OpenAICompatibleSLMClient(
            cls.base_url,
            cls.alias,
            timeout_seconds=float(os.environ.get("ICARUS_TEST_SLM_TIMEOUT", "180")),
            http_retries=0,
        )

        deadline = time.monotonic() + float(os.environ.get("ICARUS_TEST_SLM_STARTUP_TIMEOUT", "180"))
        while time.monotonic() < deadline:
            if cls.process.poll() is not None:
                cls._raise_server_startup_error()
            if cls.client.health_check(timeout_seconds=1):
                return
            time.sleep(0.5)
        cls._raise_server_startup_error("llama-server did not become ready before timeout")

    @classmethod
    def tearDownClass(cls) -> None:
        process = getattr(cls, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        log_file = getattr(cls, "log_file", None)
        if log_file is not None:
            log_file.close()

    @classmethod
    def _raise_server_startup_error(cls, reason: str = "llama-server exited during startup") -> None:
        cls.log_file.flush()
        cls.log_file.seek(0)
        tail = cls.log_file.read().decode("utf-8", errors="replace")[-4000:]
        cls.process.terminate() if cls.process.poll() is None else None
        raise RuntimeError(f"{reason}. Command used model {cls.model}:\n{tail}")

    def test_local_server_returns_a_completion(self) -> None:
        pieces = []
        reply = self.client.chat_completion(
            [
                {"role": "system", "content": "Reply with one short greeting."},
                {"role": "user", "content": "Hello."},
            ],
            temperature=0,
            max_tokens=24,
            stream=True,
            on_delta=pieces.append,
        )
        self.assertTrue(reply.strip())
        self.assertEqual("".join(pieces), reply)


if __name__ == "__main__":
    unittest.main()
