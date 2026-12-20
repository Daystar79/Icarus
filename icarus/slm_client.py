"""OpenAI-compatible client for local SLMs (llama-server, LM Studio) and Grok Build (xAI)."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


class OpenAICompatibleSLMClient:
    """Minimal stdlib HTTP client for /v1/chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        timeout_seconds: float = 120.0,
        http_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.http_retries = max(0, http_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)

    def _headers(self, *, json_body: bool = True) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _health_urls(self) -> List[str]:
        parsed = urllib.parse.urlparse(self.base_url)
        urls: List[str] = []
        if parsed.scheme and parsed.netloc:
            # llama-server exposes /health at server root (e.g. http://127.0.0.1:8080/health)
            urls.append(f"{parsed.scheme}://{parsed.netloc}/health")
        # OpenAI-compatible servers (LM Studio, vLLM, xAI) expose /v1/models
        urls.append(f"{self.base_url}/models")
        return urls

    def health_check(self, *, timeout_seconds: Optional[float] = None) -> bool:
        """Checks whether the configured SLM endpoint is reachable and ready."""
        timeout = timeout_seconds if timeout_seconds is not None else min(self.timeout_seconds, 5.0)
        headers = self._headers(json_body=False)
        for url in self._health_urls():
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except urllib.error.HTTPError as exc:
                exc.close()
                continue
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError):
                continue
        return False

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 768,
        grammar: Optional[str] = None,
        cache_prompt: Optional[bool] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        dry_multiplier: Optional[float] = None,
        dry_allowed_length: Optional[int] = None,
        stream: bool = True,
        on_delta: Optional[Callable[[str], None]] = None,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if grammar:
            # Supported by llama.cpp llama-server for constrained JSON decoding
            payload["grammar"] = grammar
        if cache_prompt is not None:
            # Supported by llama.cpp llama-server for KV-cache prefix reuse
            payload["cache_prompt"] = cache_prompt
        if frequency_penalty is not None and frequency_penalty != 0.0:
            payload["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None and presence_penalty != 0.0:
            payload["presence_penalty"] = presence_penalty
        if dry_multiplier is not None and dry_multiplier > 0.0:
            # Supported by llama.cpp llama-server (DRY n-gram repetition sampler)
            payload["dry_multiplier"] = dry_multiplier
            if dry_allowed_length is not None:
                payload["dry_allowed_length"] = dry_allowed_length

        body_bytes = json.dumps(payload).encode("utf-8")
        headers = self._headers(json_body=True)

        data: Optional[Dict[str, Any]] = None
        last_error: Optional[Exception] = None
        for attempt in range(self.http_retries + 1):
            emitted = False
            req = urllib.request.Request(
                url,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    if stream:
                        content_parts: List[str] = []
                        for raw_line in resp:
                            line = raw_line.decode("utf-8").strip()
                            if not line or line.startswith(":") or not line.startswith("data:"):
                                continue
                            chunk = line[5:].strip()
                            if chunk == "[DONE]":
                                break
                            try:
                                event = json.loads(chunk)
                            except json.JSONDecodeError as exc:
                                raise RuntimeError(f"SLM returned invalid streaming JSON from {url}: {exc}") from exc
                            choices = event.get("choices") if isinstance(event, dict) else None
                            if not choices:
                                continue
                            delta = choices[0].get("delta", {}) if isinstance(choices[0], dict) else {}
                            piece = delta.get("content") if isinstance(delta, dict) else None
                            if isinstance(piece, str) and piece:
                                emitted = True
                                content_parts.append(piece)
                                if on_delta is not None:
                                    on_delta(piece)
                        if not content_parts:
                            raise RuntimeError(f"SLM returned no streamed content from {url}")
                        return "".join(content_parts)
                    raw_body = resp.read().decode("utf-8")
                try:
                    parsed = json.loads(raw_body)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"SLM returned invalid JSON from {url}: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"SLM returned non-object JSON from {url}: {parsed!r}")
                data = parsed
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                exc.close()
                err = RuntimeError(f"SLM HTTP {exc.code} from {url}: {detail}")
                if exc.code in TRANSIENT_HTTP_STATUSES and attempt < self.http_retries:
                    last_error = err
                    self._sleep_backoff(attempt)
                    continue
                raise err from exc
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                if emitted:
                    raise RuntimeError(f"SLM stream interrupted from {url}: {exc}") from exc
                err = RuntimeError(f"Could not reach SLM endpoint {url}: {exc}")
                if attempt < self.http_retries:
                    last_error = err
                    self._sleep_backoff(attempt)
                    continue
                raise err from exc

        if data is None:
            raise last_error or RuntimeError(f"SLM request failed for {url}")

        choices = data.get("choices") or []
        if not choices or not isinstance(choices, list):
            raise RuntimeError(f"SLM returned no choices: {data}")
        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise RuntimeError(f"SLM choice missing message object: {first!r}")
        content = first["message"].get("content")
        if content is None:
            raise RuntimeError(f"SLM message missing content: {first!r}")
        return str(content)

    def _sleep_backoff(self, attempt: int) -> None:
        if self.retry_backoff_seconds > 0:
            time.sleep(self.retry_backoff_seconds * (2**attempt))
