"""Minimal Anthropic Messages API client (standard library only).

Supports plain and streaming (SSE) responses, retries with backoff on
rate limits / overloads, and clear error messages.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterator

API_VERSION = "2023-06-01"
RETRY_STATUSES = {429, 500, 502, 503, 529}


class LLMError(Exception):
    """Any failure talking to the language model."""


@dataclass
class LLMConfig:
    api_key: str
    model: str = "claude-sonnet-5-5"
    base_url: str = "https://api.anthropic.com"
    max_tokens: int = 1024
    temperature: float = 0.7
    timeout: float = 60.0
    max_retries: int = 3

    @classmethod
    def from_env(cls) -> "LLMConfig | None":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            return None
        return cls(api_key=key,
                   model=os.environ.get("CHATMATE_MODEL", cls.model),
                   base_url=os.environ.get("ANTHROPIC_BASE_URL", cls.base_url).rstrip("/"))


class AnthropicClient:
    def __init__(self, config: LLMConfig, sleep: Callable[[float], None] = time.sleep):
        self.cfg = config
        self._sleep = sleep

    # -- public --
    def complete(self, messages: list[dict], system: str = "") -> str:
        with self._open(self._body(messages, system, stream=False)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        if not text:
            raise LLMError("the model returned an empty reply")
        return text

    def stream(self, messages: list[dict], system: str = "") -> Iterator[str]:
        with self._open(self._body(messages, system, stream=True)) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except ValueError:
                    continue
                kind = event.get("type")
                if kind == "content_block_delta" and event.get("delta", {}).get("type") == "text_delta":
                    yield event["delta"]["text"]
                elif kind == "error":
                    raise LLMError(event.get("error", {}).get("message", "stream error"))
                elif kind == "message_stop":
                    return

    # -- internals --
    def _body(self, messages, system, stream) -> dict:
        body = {"model": self.cfg.model, "max_tokens": self.cfg.max_tokens,
                "temperature": self.cfg.temperature, "messages": messages}
        if system:
            body["system"] = system
        if stream:
            body["stream"] = True
        return body

    def _open(self, body: dict):
        data = json.dumps(body).encode("utf-8")
        headers = {"content-type": "application/json", "x-api-key": self.cfg.api_key,
                   "anthropic-version": API_VERSION}
        url = f"{self.cfg.base_url}/v1/messages"
        for attempt in range(self.cfg.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                return urllib.request.urlopen(req, timeout=self.cfg.timeout)
            except urllib.error.HTTPError as exc:
                detail = self._error_detail(exc)
                if exc.code in RETRY_STATUSES and attempt < self.cfg.max_retries:
                    self._sleep(self._delay(exc, attempt))
                    continue
                if exc.code in (401, 403):
                    raise LLMError(f"authentication failed ({exc.code}): check ANTHROPIC_API_KEY") from exc
                raise LLMError(f"API error {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.cfg.max_retries:
                    self._sleep(2 ** attempt)
                    continue
                raise LLMError(f"network error: {getattr(exc, 'reason', exc)}") from exc
        raise LLMError("retries exhausted")

    @staticmethod
    def _error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            return json.loads(exc.read().decode("utf-8"))["error"]["message"]
        except Exception:  # noqa: BLE001 - best effort only
            return exc.reason or "unknown error"

    @staticmethod
    def _delay(exc: urllib.error.HTTPError, attempt: int) -> float:
        try:
            return min(float(exc.headers.get("retry-after", "")), 30.0)
        except (TypeError, ValueError):
            return float(2 ** attempt)
