"""Pluggable LLM Synthesizer Backends (ADR-002) — Zero external SDK bloat!

Supports:
  - `gemini`    : Google Gemini REST API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
  - `openai`    : OpenAI / OpenRouter / vLLM compatible API (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`)
  - `anthropic` : Anthropic Messages API (`ANTHROPIC_API_KEY`)
  - `ollama`    : Local open-weights via Ollama (`http://localhost:11434/api/chat`, $0 cost)
  - `scripted`  : Deterministic test double strictly for `pytest` CI (refused in real benchmarks!)

Upgrades in v0.2:
  - True multi-turn conversation history (`generate_chat(system_prompt, messages, temperature)`)
  - Explicit `LLMResponseBlockedError` guard for empty / safety-blocked API responses (`BUG-CODE-14`)
  - Per-model pricing lookup table + `thoughtsTokenCount` (`thinking_tokens`) billed at output rate (`§8.8`)
  - Cache JSON preserves `uncached_latency_ms` & `uncached_estimated_usd` so paper metrics never zero out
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

# Conservative published API pricing (USD per 1M input / output tokens; thinking tokens billed at output rate).
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3-flash-preview": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.1-pro-preview": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
}


def estimate_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    thinking_tokens: int = 0,
    default_rates: tuple[float, float] = (0.15, 0.60),
) -> float:
    """Compute estimated USD cost billing `thinking_tokens` at output rate (longest prefix match)."""
    m = model_id.lower()
    in_rate, out_rate = default_rates
    best_len = 0
    for prefix, rates in MODEL_PRICING_USD_PER_M.items():
        if prefix in m and len(prefix) > best_len:
            in_rate, out_rate = rates
            best_len = len(prefix)
    billable_out = completion_tokens + thinking_tokens
    return round((prompt_tokens * in_rate + billable_out * out_rate) / 1_000_000.0, 6)


class LLMResponseBlockedError(RuntimeError):
    """Raised cleanly when an LLM API returns empty candidates or a safety/recitation block (BUG-CODE-14)."""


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
    thinking_tokens: int = 0
    uncached_latency_ms: float = 0.0
    uncached_estimated_usd: float = 0.0

    def __post_init__(self) -> None:
        if not self.cached:
            if self.uncached_latency_ms == 0.0:
                self.uncached_latency_ms = self.latency_ms
            if self.uncached_estimated_usd == 0.0:
                self.uncached_estimated_usd = self.estimated_usd


class SynthesizerBackend(ABC):
    provider_name: str = "abstract"
    is_test_double: bool = False

    def __init__(self, model_id: str, cache_dir: Optional[Path] = None) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir

    @abstractmethod
    def _call_chat_raw(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> LLMResponse:
        raise NotImplementedError

    def _call_raw(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        return self._call_chat_raw(
            system_prompt, [{"role": "user", "content": user_prompt}], temperature
        )

    def generate_chat(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Multi-turn chat generation with deterministic disk caching & accurate uncached cost retention."""
        cache_file: Optional[Path] = None
        if self.cache_dir is not None and not self.is_test_double:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(messages, sort_keys=True, ensure_ascii=False)
            extra_tag = getattr(self, "_cache_extra", "")
            key = hashlib.sha256(
                f"{self.provider_name}|{self.model_id}|{temperature}|{extra_tag}|{system_prompt}|{serialized}".encode("utf-8")
            ).hexdigest()
            cache_file = self.cache_dir / f"{key}.json"
            if cache_file.exists():
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                return LLMResponse(
                    text=raw["text"],
                    provider=raw["provider"],
                    model_id=raw["model_id"],
                    prompt_tokens=int(raw.get("prompt_tokens", 0)),
                    completion_tokens=int(raw.get("completion_tokens", 0)),
                    latency_ms=0.0,
                    estimated_usd=0.0,
                    cached=True,
                    thinking_tokens=int(raw.get("thinking_tokens", 0)),
                    uncached_latency_ms=float(raw.get("uncached_latency_ms", 0.0)),
                    uncached_estimated_usd=float(raw.get("uncached_estimated_usd", 0.0)),
                )

        resp = self._call_chat_raw(system_prompt, messages, temperature)
        if cache_file is not None:
            cache_file.write_text(
                json.dumps(
                    {
                        "text": resp.text,
                        "provider": resp.provider,
                        "model_id": resp.model_id,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "thinking_tokens": resp.thinking_tokens,
                        "uncached_latency_ms": resp.uncached_latency_ms,
                        "uncached_estimated_usd": resp.uncached_estimated_usd,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return resp

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> LLMResponse:
        """Single-turn convenience wrapper over `generate_chat`."""
        return self.generate_chat(
            system_prompt, [{"role": "user", "content": user_prompt}], temperature=temperature
        )


def _post_json(url: str, headers: dict[str, str], body: dict, timeout_s: int = 90, max_retries: int = 6) -> dict:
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
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise last_err from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", str(e))
            last_err = RuntimeError(f"Network/timeout error calling {safe_url}: {reason}")
            if attempt < max_retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise last_err from e
    assert last_err is not None
    raise last_err


class GeminiBackend(SynthesizerBackend):
    provider_name = "gemini"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash-lite",
        cache_dir: Optional[Path] = None,
        thinking_budget: Optional[int] = None,
    ) -> None:
        super().__init__(model_id=model_id, cache_dir=cache_dir)
        self.thinking_budget = thinking_budget
        self._cache_extra = f"tb={thinking_budget}" if thinking_budget is not None else ""
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise EnvironmentError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")

    def _call_chat_raw(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
        ]
        gen_cfg: dict = {
            "temperature": temperature,
            "maxOutputTokens": 8192,
        }
        if self.thinking_budget is not None:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": int(self.thinking_budget)}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        t0 = time.perf_counter()
        data = _post_json(url, headers, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        candidates = data.get("candidates") or []
        if not candidates:
            block_reason = data.get("promptFeedback", {}).get("blockReason", "EMPTY_CANDIDATES")
            raise LLMResponseBlockedError(f"Gemini returned no candidates (reason={block_reason})")
        cand0 = candidates[0]
        finish = cand0.get("finishReason", "")
        parts = cand0.get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip():
            raise LLMResponseBlockedError(
                f"Gemini returned empty text content (finishReason={finish or 'UNKNOWN'})"
            )
        usage = data.get("usageMetadata", {})
        pt = int(usage.get("promptTokenCount", 0))
        ct = int(usage.get("candidatesTokenCount", 0))
        tt = int(usage.get("thoughtsTokenCount", 0))
        usd = estimate_usd(self.model_id, pt, ct, tt, default_rates=(0.10, 0.40))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model_id=self.model_id,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=round(dt_ms, 2),
            estimated_usd=usd,
            thinking_tokens=tt,
        )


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

    def _call_chat_raw(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        api_msgs = [{"role": "system", "content": system_prompt}] + [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        payload = {
            "model": self.model_id,
            "temperature": temperature,
            "max_tokens": 2048,
            "messages": api_msgs,
        }
        t0 = time.perf_counter()
        data = _post_json(url, {"Authorization": f"Bearer {self.api_key}"}, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        choices = data.get("choices") or []
        if not choices:
            raise LLMResponseBlockedError("OpenAI-compatible endpoint returned empty choices")
        text = (choices[0].get("message") or {}).get("content") or ""
        if not text.strip():
            raise LLMResponseBlockedError(
                f"OpenAI returned empty content (finish_reason={choices[0].get('finish_reason')})"
            )
        usage = data.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        tt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
        usd = estimate_usd(self.model_id, pt, ct, tt, default_rates=(0.15, 0.60))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model_id=self.model_id,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=round(dt_ms, 2),
            estimated_usd=usd,
            thinking_tokens=tt,
        )


class AnthropicBackend(SynthesizerBackend):
    provider_name = "anthropic"

    def __init__(self, model_id: str = "claude-3-5-sonnet-latest", cache_dir: Optional[Path] = None) -> None:
        super().__init__(model_id=model_id, cache_dir=cache_dir)
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise EnvironmentError("Missing ANTHROPIC_API_KEY environment variable.")

    def _call_chat_raw(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> LLMResponse:
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": self.model_id,
            "max_tokens": 2048,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        }
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        t0 = time.perf_counter()
        data = _post_json(url, headers, payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if not text.strip():
            raise LLMResponseBlockedError(f"Anthropic returned empty text (stop_reason={data.get('stop_reason')})")
        usage = data.get("usage", {})
        pt = int(usage.get("input_tokens", 0))
        ct = int(usage.get("output_tokens", 0))
        usd = estimate_usd(self.model_id, pt, ct, 0, default_rates=(3.0, 15.0))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model_id=self.model_id,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=round(dt_ms, 2),
            estimated_usd=usd,
        )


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

    def _call_chat_raw(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> LLMResponse:
        url = f"{self.host}/api/chat"
        api_msgs = [{"role": "system", "content": system_prompt}] + [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        payload = {
            "model": self.model_id,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": api_msgs,
        }
        t0 = time.perf_counter()
        data = _post_json(url, {}, payload, timeout_s=180)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        text = (data.get("message") or {}).get("content") or ""
        if not text.strip():
            raise LLMResponseBlockedError("Ollama returned empty content")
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
        self.seen_conversations: list[list[dict[str, str]]] = []

    def _call_chat_raw(
        self, system_prompt: str, messages: list[dict[str, str]], temperature: float
    ) -> LLMResponse:
        self.seen_conversations.append([dict(m) for m in messages])
        txt = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        prompt_chars = sum(len(m["content"]) for m in messages)
        return LLMResponse(txt, self.provider_name, self.model_id, prompt_chars // 4, len(txt) // 4, 0.1, 0.0)


def create_backend(
    provider: str,
    model_id: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    thinking_budget: Optional[int] = None,
) -> SynthesizerBackend:
    p = provider.lower().strip()
    if p == "gemini":
        return GeminiBackend(
            model_id=model_id or "gemini-2.5-flash-lite",
            cache_dir=cache_dir,
            thinking_budget=thinking_budget,
        )
    if p == "openai":
        return OpenAICompatBackend(model_id=model_id or "gpt-4o-mini", cache_dir=cache_dir)
    if p == "anthropic":
        return AnthropicBackend(model_id=model_id or "claude-3-5-sonnet-latest", cache_dir=cache_dir)
    if p == "ollama":
        return OllamaBackend(model_id=model_id or "qwen2.5-coder:7b", cache_dir=cache_dir)
    raise ValueError(f"Unknown provider '{provider}'. Choose: gemini, openai, anthropic, ollama.")
