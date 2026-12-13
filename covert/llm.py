"""Thin OpenRouter client with retries, JSON parsing, cost tracking and a hard budget cap."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

API_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENROUTER_API_KEY not set (env var or .env)")


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Ledger:
    """Thread-safe running cost in USD, shared by every call in a run."""

    budget_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def charge(self, usage: dict) -> None:
        with self._lock:
            self.calls += 1
            self.spent_usd += float(usage.get("cost") or 0.0)
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            self.cached_tokens += int(details.get("cached_tokens") or 0)

    def check(self) -> None:
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(f"budget ${self.budget_usd:.2f} reached (spent ${self.spent_usd:.4f})")

    def summary(self) -> dict:
        return {
            "spent_usd": round(self.spent_usd, 4),
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
        }


@dataclass
class ModelSpec:
    """A model id plus sampling settings. reasoning=None leaves the provider default."""

    model: str
    temperature: float | None = None
    reasoning: str | None = None  # "low" | "medium" | "high" | None
    max_tokens: int = 2000


class Client:
    def __init__(self, ledger: Ledger, timeout: float = 120.0):
        self.ledger = ledger
        self.http = httpx.Client(
            timeout=timeout,
            headers={"Authorization": f"Bearer {load_key()}", "X-Title": "covert-channel-repro"},
        )

    def chat(self, spec: ModelSpec, system: str, user_parts: list[str], retries: int = 4) -> str:
        """Send one request. user_parts are joined into one user message; for Anthropic models the
        first part (the growing history) is marked cacheable so repeated rounds hit the prompt cache."""
        self.ledger.check()
        is_anthropic = spec.model.startswith("anthropic/")
        content = []
        for i, part in enumerate(user_parts):
            if not part:
                continue
            block = {"type": "text", "text": part}
            if is_anthropic and i == 0 and len(user_parts) > 1:
                block["cache_control"] = {"type": "ephemeral"}
            content.append(block)
        body: dict = {
            "model": spec.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": spec.max_tokens,
            "usage": {"include": True},
        }
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        if spec.reasoning:
            body["reasoning"] = {"effort": spec.reasoning}

        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                r = self.http.post(API_URL, json=body)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                data = r.json()
                if "error" in data:
                    raise RuntimeError(str(data["error"])[:300])
                self.ledger.charge(data.get("usage") or {})
                msg = data["choices"][0]["message"]
                return msg.get("content") or ""
            except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{spec.model} failed after {retries} attempts: {last_err}")


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json(text: str) -> dict | None:
    """Lenient: take the outermost {...} in the reply."""
    m = _JSON_RE.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
