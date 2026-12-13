"""Minimal client for local OpenAI-compatible servers (Ollama, llama-server, LM Studio).

Each role (learner, sender, receiver, overseer) can point at a different
server/model, given as "base_url|model", e.g.
    http://localhost:11434/v1|qwen2.5:3b       (Ollama)
    http://localhost:8080/v1|minimax           (llama-server)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import requests


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str

    @classmethod
    def parse(cls, spec: str) -> "Endpoint":
        if "|" in spec:
            url, model = spec.split("|", 1)
        else:  # bare model name -> local Ollama
            url, model = "http://localhost:11434/v1", spec
        return cls(url.rstrip("/"), model)

    def chat(self, system: str, user: str, *, max_tokens: int = 400,
             temperature: float = 0.7, json_mode: bool = False, timeout: float = 600) -> str:
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=timeout)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"].get("content") or ""
        # reasoning models (deepseek-r1, MiniMax) may inline their thinking
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_json(text: str) -> dict:
    """Parse the first JSON object in a model reply (small models add chatter)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError(f"no JSON in reply: {text[:200]!r}")
        return json.loads(m.group(0))
