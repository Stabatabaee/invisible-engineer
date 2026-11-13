"""
Thin client for locally hosted open-weight models served by Ollama.

Every call is deterministic as far as the backend allows (temperature 0, fixed
seed), constrained to a JSON schema when one is given, and appended to a JSONL
log with model digest, token counts and latency, so results in the paper can be
traced back to exact model versions and prompts.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")  # one server per GPU group
DEFAULT_SEED = 42


@dataclass
class LLMResult:
    content: str
    parsed: dict | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class LocalLLM:
    def __init__(self, model: str, log_path: Path | None = None,
                 num_ctx: int = 16384, seed: int = DEFAULT_SEED, timeout: int = 600):
        self.model = model
        self.log_path = log_path
        self.num_ctx = num_ctx
        self.seed = seed
        self.timeout = timeout
        self.digest = self._digest()
        self.capabilities = self._capabilities()

    def _capabilities(self) -> list[str]:
        try:
            r = requests.post(f"{OLLAMA_URL}/api/show", json={"model": self.model}, timeout=30)
            return r.json().get("capabilities", [])
        except Exception:
            return []

    def resolve_think(self, think: bool | str | None) -> bool | str | None:
        """Map a requested reasoning mode onto what this model supports.

        Models without the 'thinking' capability get no think field at all.
        gpt-oss cannot switch reasoning off, only down to "low".
        """
        if think is None or "thinking" not in self.capabilities:
            return None
        if self.model.startswith("gpt-oss"):
            if think is False:
                return "low"
            if think is True:
                return "medium"
        return think

    def _digest(self) -> str | None:
        try:
            tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()["models"]
            return next((m["digest"] for m in tags if m["name"] == self.model), None)
        except Exception:
            return None

    def chat(self, messages: list[dict], schema: dict | None = None,
             think: bool | str | None = None, tag: str = "") -> LLMResult:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "seed": self.seed, "num_ctx": self.num_ctx},
        }
        if schema is not None:
            body["format"] = schema
        think = self.resolve_think(think)
        if think is not None:
            body["think"] = think

        t0 = time.time()
        for attempt in range(3):  # retry on timeouts / server errors (shared GPUs, model swaps)
            try:
                r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=self.timeout)
                r.raise_for_status()
                break
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if attempt == 2 or (status is not None and status < 500):
                    raise
                time.sleep(30 * (attempt + 1))
        d = r.json()
        secs = time.time() - t0

        content = d["message"]["content"]
        parsed = None
        if schema is not None:
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = None

        res = LLMResult(content, parsed, self.model, d.get("prompt_eval_count", 0),
                        d.get("eval_count", 0), secs)
        self._log(messages, schema, res, tag, think)
        return res

    def _log(self, messages, schema, res: LLMResult, tag: str, think):
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag,
            "model": self.model, "digest": self.digest, "seed": self.seed,
            "think": think,
            "messages": messages, "schema": schema is not None,
            "content": res.content, "parsed_ok": res.parsed is not None,
            "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
            "seconds": round(res.seconds, 3),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
