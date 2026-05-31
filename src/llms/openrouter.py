"""OpenRouter unified gateway client.

Set OPENROUTER_API_KEY env var. Verify model IDs against the current
catalog at https://openrouter.ai/models before each experiment campaign.
"""

import os
import time
import requests
from .base import LLMClient


class OpenRouterClient(LLMClient):
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, model: str, name: str | None = None,
                 temperature: float = 0.7, max_tokens: int = 4096,
                 timeout: int = 60, max_retries: int = 6,
                 retry_backoff: float = 2.0, max_sleep_seconds: float = 60.0):
        self.model = model
        self.name = name or model.split("/")[-1]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.max_sleep_seconds = max_sleep_seconds

    def complete(self, system: str, user: str) -> str:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY env var not set")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "https://example.local/marl-llm"),
            "X-Title": "MARL-LLM-Benchmark",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(self.ENDPOINT, headers=headers, json=body,
                                     timeout=self.timeout)
            except requests.RequestException as e:
                last_err = e
                self._sleep(attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                retry_after = self._extract_retry_after(resp)
                self._sleep(attempt, retry_after)
                continue
            resp.raise_for_status()
            try:
                return resp.json()["choices"][0]["message"]["content"]
            except (KeyError, ValueError) as e:
                raise RuntimeError(f"unexpected response: {resp.text[:500]}") from e
        raise RuntimeError(f"{self.model} failed after {self.max_retries} attempts: {last_err}")

    def _sleep(self, attempt: int, retry_after: float | None = None) -> None:
        if attempt >= self.max_retries - 1:
            return
        if retry_after is not None and retry_after > 0:
            wait = min(retry_after, self.max_sleep_seconds)
        else:
            wait = min(self.retry_backoff ** attempt, self.max_sleep_seconds)
        time.sleep(wait)

    @staticmethod
    def _extract_retry_after(resp) -> float | None:
        # OpenRouter surfaces upstream Retry-After via header *or* error.metadata
        header = resp.headers.get("Retry-After")
        if header:
            try:
                return float(header)
            except ValueError:
                pass
        try:
            meta = resp.json().get("error", {}).get("metadata", {})
            ra = meta.get("retry_after_seconds") or meta.get("retry_after_seconds_raw")
            if ra is not None:
                return float(ra)
        except (ValueError, AttributeError):
            pass
        return None


# 5-model benchmark lineup spanning families/region/closed-vs-open weights.
# Re-verify IDs with scripts/verify_lineup.py before each run.
LINEUP_2026: list[dict] = [
    {"id": "anthropic/claude-haiku-4.5",         "name": "claude-haiku-4.5",   "family": "anthropic"},
    {"id": "openai/gpt-5-mini",                   "name": "gpt-5-mini",         "family": "openai"},
    {"id": "google/gemini-2.5-flash",             "name": "gemini-2.5-flash",   "family": "google"},
    {"id": "deepseek/deepseek-chat-v3.1",         "name": "deepseek-v3.1",      "family": "deepseek"},
    {"id": "qwen/qwen3-next-80b-a3b-instruct",    "name": "qwen3-next-80b-a3b", "family": "qwen"},
]


def build_lineup() -> dict[str, OpenRouterClient]:
    return {e["name"]: OpenRouterClient(model=e["id"], name=e["name"])
            for e in LINEUP_2026}
