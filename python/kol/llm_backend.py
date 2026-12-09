"""Pluggable LLM Synthesizer Backends (ADR-002) — Zero external SDK bloat!

Supports:
  - `gemini`    : Google Gemini REST API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
  - `openai`    : OpenAI / OpenRouter / vLLM compatible API (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`)
  - `anthropic` : Anthropic Messages API (`ANTHROPIC_API_KEY`)
  - `ollama`    : Local open-weights via Ollama (`http://localhost:11434/api/chat`, $0 cost)
  - `scripted`  : Deterministic test double strictly for `pytest` CI (refused in real benchmarks!)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class LLMResponse:
    text: str
    provider: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_usd: float
    cached: bool = False


class SynthesizerBackend(ABC):
    provider_name: str = "abstract"
    is_test_double: bool = False

    def __init__(self, model_id: str, cache_dir: Optional[Path] = None) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir

    @abstractmethod
    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        raise NotImplementedError

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> LLMResponse:
        cache_file: Optional[Path] = None
        if self.cache_dir is not None and not self.is_test_double:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(
                f"{self.provider_name}|{self.model_id}|{temperature}|{system_prompt}|{user_prompt}".encode("utf-8")
            ).hexdigest()
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                return LLMResponse(
                    text=raw["text"],
                    provider=raw["provider"],
                    model_id=raw["model_id"],
                    prompt_tokens=raw["prompt_tokens"],
                    completion_tokens=raw["completion_tokens"],
                    latency_ms=0.0,
                    estimated_usd=0.0,
                    cached=True,
                )

        resp = self._call_raw(system_prompt, user_prompt, temperature)
        if cache_file is not None:
            cache_file.write_text(
                json.dumps(
                    {
                        "text": resp.text,
                        "provider": resp.provider,
                        "model_id": resp.model_id,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return resp


def _post_json(url: str, headers: dict[str, str], body: dict, timeout_s: int = 90, max_retries: int = 4) -> dict:
    payload_bytes = json.dumps(body).encode("utf-8")
    safe_url = url.split("?")[0]
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            last_err = RuntimeError(f"HTTP {e.code} from {safe_url}: {detail}")
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(2.0 * (2**attempt))
                continue
            raise last_err from e
        except urllib.error.URLError as e:
            last_err = RuntimeError(f"Network error calling {safe_url}: {e.reason}")
            if attempt < max_retries:
                time.sleep(2.0 * (2**attempt))
                continue
            raise last_err from e
    assert last_err is not None
    raise last_err


class GeminiBackend(SynthesizerBackend):
    provider_name = "gemini"

    def __init__(self, model_id: str = "gemini-3.5-flash-lite", cache_dir: Optional[Path] = None) -> None:
        super().__init__(model_id=model_id, cache_dir=cache_dir)
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise EnvironmentError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")

    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": 4096,
            },
        }
        t0 = time.perf_counter()
        data = _post_json(url, headers, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata", {})
        pt = int(usage.get("promptTokenCount", 0))
        ct = int(usage.get("candidatesTokenCount", 0))
        # Flash-Lite conservative pricing estimate ($0.10/M input, $0.40/M output)
        usd = (pt * 0.10 + ct * 0.40) / 1_000_000.0
        return LLMResponse(text, self.provider_name, self.model_id, pt, ct, round(dt_ms, 2), round(usd, 6))


class OpenAICompatBackend(SynthesizerBackend):
    provider_name = "openai"

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(model_id=model_id, cache_dir=cache_dir)
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise EnvironmentError("Missing OPENAI_API_KEY environment variable.")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_id,
            "temperature": temperature,
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        data = _post_json(url, {"Authorization": f"Bearer {self.api_key}"}, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        usd = (pt * 0.15 + ct * 0.60) / 1_000_000.0
        return LLMResponse(text, self.provider_name, self.model_id, pt, ct, round(dt_ms, 2), round(usd, 6))


class AnthropicBackend(SynthesizerBackend):
    provider_name = "anthropic"

    def __init__(self, model_id: str = "claude-3-5-sonnet-latest", cache_dir: Optional[Path] = None) -> None:
        super().__init__(model_id=model_id, cache_dir=cache_dir)
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise EnvironmentError("Missing ANTHROPIC_API_KEY environment variable.")

    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": self.model_id,
            "max_tokens": 2048,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        t0 = time.perf_counter()
        data = _post_json(url, headers, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        text = data["content"][0]["text"]
        usage = data.get("usage", {})
        pt = int(usage.get("input_tokens", 0))
        ct = int(usage.get("output_tokens", 0))
        usd = (pt * 3.0 + ct * 15.0) / 1_000_000.0
        return LLMResponse(text, self.provider_name, self.model_id, pt, ct, round(dt_ms, 2), round(usd, 6))


class OllamaBackend(SynthesizerBackend):
    provider_name = "ollama"

    def __init__(
        self,
        model_id: str = "qwen2.5-coder:7b",
        host: str = "http://localhost:11434",
        cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(model_id=model_id, cache_dir=cache_dir)
        self.host = host.rstrip("/")

    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model_id,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        data = _post_json(url, {}, payload, timeout_s=180)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        text = data["message"]["content"]
        pt = int(data.get("prompt_eval_count", 0))
        ct = int(data.get("eval_count", 0))
        return LLMResponse(text, self.provider_name, self.model_id, pt, ct, round(dt_ms, 2), 0.0)


class ScriptedTestBackend(SynthesizerBackend):
    """Deterministic scripted backend STRICTLY for unit/CI tests (never for paper benchmarks!)."""

    provider_name = "scripted_test"
    is_test_double = True

    def __init__(self, responses: list[str]) -> None:
        super().__init__(model_id="scripted-ci-fixture", cache_dir=None)
        self._responses = list(responses)
        self._idx = 0

    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        txt = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return LLMResponse(txt, self.provider_name, self.model_id, len(user_prompt) // 4, len(txt) // 4, 0.1, 0.0)


def create_backend(provider: str, model_id: Optional[str] = None, cache_dir: Optional[Path] = None) -> SynthesizerBackend:
    p = provider.lower().strip()
    if p == "gemini":
        return GeminiBackend(model_id=model_id or "gemini-3.5-flash-lite", cache_dir=cache_dir)
    if p == "openai":
        return OpenAICompatBackend(model_id=model_id or "gpt-4o-mini", cache_dir=cache_dir)
    if p == "anthropic":
        return AnthropicBackend(model_id=model_id or "claude-3-5-sonnet-latest", cache_dir=cache_dir)
    if p == "ollama":
        return OllamaBackend(model_id=model_id or "qwen2.5-coder:7b", cache_dir=cache_dir)
    raise ValueError(f"Unknown provider '{provider}'. Choose: gemini, openai, anthropic, ollama.")
