"""OpenAI-compatible LLM, Vision, and Embedding client with retry, rate-limiting, and usage tracking."""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from openai import OpenAI

from src.config import Settings


@dataclass
class UsageTracker:
    """Tracks token usage, wall-clock latency, call counts, and USD cost."""

    llm_calls: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_latency_s: float = 0.0

    vision_calls: int = 0
    vision_prompt_tokens: int = 0
    vision_completion_tokens: int = 0
    vision_latency_s: float = 0.0

    embedding_calls: int = 0
    embedding_tokens: int = 0
    embedding_latency_s: float = 0.0

    def reset(self) -> None:
        self.llm_calls = 0
        self.llm_prompt_tokens = 0
        self.llm_completion_tokens = 0
        self.llm_latency_s = 0.0
        self.vision_calls = 0
        self.vision_prompt_tokens = 0
        self.vision_completion_tokens = 0
        self.vision_latency_s = 0.0
        self.embedding_calls = 0
        self.embedding_tokens = 0
        self.embedding_latency_s = 0.0

    def total_cost_usd(self, settings: Settings) -> float:
        llm_cost = (
            (self.llm_prompt_tokens / 1_000_000.0) * settings.llm_input_cost_per_1m
            + (self.llm_completion_tokens / 1_000_000.0) * settings.llm_output_cost_per_1m
        )
        vision_cost = (
            (self.vision_prompt_tokens / 1_000_000.0) * settings.vision_input_cost_per_1m
            + (self.vision_completion_tokens / 1_000_000.0) * settings.vision_output_cost_per_1m
        )
        embed_cost = (self.embedding_tokens / 1_000_000.0) * settings.embedding_cost_per_1m
        return round(llm_cost + vision_cost + embed_cost, 6)

    def to_dict(self, settings: Settings) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "llm_prompt_tokens": self.llm_prompt_tokens,
            "llm_completion_tokens": self.llm_completion_tokens,
            "llm_latency_s": round(self.llm_latency_s, 3),
            "vision_calls": self.vision_calls,
            "vision_prompt_tokens": self.vision_prompt_tokens,
            "vision_completion_tokens": self.vision_completion_tokens,
            "vision_latency_s": round(self.vision_latency_s, 3),
            "embedding_calls": self.embedding_calls,
            "embedding_tokens": self.embedding_tokens,
            "embedding_latency_s": round(self.embedding_latency_s, 3),
            "total_cost_usd": self.total_cost_usd(settings),
        }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output (handles markdown fences or trailing text)."""
    text = raw_text.strip()
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost balanced braces
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model response: {text[:200]}")

    depth = 0
    in_str = False
    escape = False
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

    candidate = text[start : end + 1] if end != -1 else text[start:]
    # Clean trailing commas before } or ]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Salvage truncated JSON (e.g., max_tokens hit mid-string on dense multi-page resumes)
    repaired = _repair_truncated_json(candidate)
    parsed = json.loads(repaired)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON root is not an object")
    return parsed


def _repair_truncated_json(text: str) -> str:
    """Close unterminated strings and open brackets/braces to salvage truncated JSON objects."""
    stack: list[str] = []
    in_str = False
    escape = False
    last_good_pos = 0
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            if not in_str:
                last_good_pos = i + 1
            continue
        if not in_str:
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
                last_good_pos = i + 1
            elif ch in "}]":
                if stack and stack[-1] == ch:
                    stack.pop()
                last_good_pos = i + 1
            elif ch in ",:":
                last_good_pos = i + 1

    # Try progressively trimming back to a clean structural boundary and closing open delimiters
    attempts = [text]
    if in_str:
        attempts.insert(0, text + '"')
    # Trim back to last comma or newline outside incomplete token
    for sep in ("\n", ","):
        idx = text.rfind(sep)
        if idx > 10:
            attempts.append(text[:idx])

    for base in attempts:
        # Recompute stack on base
        st: list[str] = []
        ins = False
        esc = False
        for ch in base:
            if esc:
                esc = False
                continue
            if ch == "\\" and ins:
                esc = True
                continue
            if ch == '"':
                ins = not ins
            elif not ins:
                if ch == "{":
                    st.append("}")
                elif ch == "[":
                    st.append("]")
                elif ch in "}]" and st and st[-1] == ch:
                    st.pop()
        fixed = base.rstrip()
        if ins:
            fixed += '"'
        # Drop dangling key/colon/comma at end
        fixed = re.sub(r',\s*"[^"]*"\s*:\s*$', "", fixed)
        fixed = re.sub(r'[:,]\s*$', "", fixed)
        fixed = fixed + "".join(reversed(st))
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            obj = json.loads(fixed)
            if isinstance(obj, dict):
                return fixed
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not repair truncated JSON ({len(text)} chars)")


class LLMClient:
    """Unified OpenAI-compatible client for chat, vision OCR, and embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.usage = UsageTracker()
        self._last_call_ts = 0.0

        self._chat_client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=180.0,
        )
        self._vision_client = OpenAI(
            base_url=settings.vision_base_url,
            api_key=settings.vision_api_key,
            timeout=240.0,
        )
        self._embed_client = OpenAI(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            timeout=120.0,
        )

    def _respect_rate_limit(self) -> None:
        if self.settings.llm_rpm_limit > 0:
            min_interval = 60.0 / self.settings.llm_rpm_limit
            elapsed = time.perf_counter() - self._last_call_ts
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            self._last_call_ts = time.perf_counter()

    def _call_with_retry(self, fn, max_retries: int = 4):
        delay = 2.0
        for attempt in range(max_retries):
            try:
                self._respect_rate_limit()
                return fn()
            except Exception as exc:
                msg = str(exc).lower()
                retryable = any(k in msg for k in ("429", "rate", "timeout", "503", "502", "connection"))
                if attempt == max_retries - 1 or not retryable:
                    raise
                time.sleep(delay)
                delay *= 2.0

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[dict[str, Any], str]:
        """Request a structured JSON object response from the LLM."""

        def _invoke():
            kwargs: dict[str, Any] = {
                "model": self.settings.llm_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            if "localhost" in self.settings.llm_base_url or "127.0.0.1" in self.settings.llm_base_url:
                kwargs["extra_body"] = {"keep_alive": "10m"}
            return self._chat_client.chat.completions.create(**kwargs)

        t0 = time.perf_counter()
        resp = self._call_with_retry(_invoke)
        dt = time.perf_counter() - t0

        content = resp.choices[0].message.content or "{}"
        self.usage.llm_calls += 1
        self.usage.llm_latency_s += dt
        if resp.usage:
            self.usage.llm_prompt_tokens += resp.usage.prompt_tokens or 0
            self.usage.llm_completion_tokens += resp.usage.completion_tokens or 0

        parsed = extract_json_object(content)
        return parsed, content

    def vision_transcribe(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        prompt: str | None = None,
    ) -> str:
        """Transcribe a scanned resume page or image in natural reading order using a Vision LLM."""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        user_text = prompt or (
            "Transcribe ALL text from this resume image accurately and verbatim in natural reading order. "
            "If the resume has two columns (such as a left sidebar and a right main column), read the ENTIRE "
            "left column from top to bottom first, then read the ENTIRE right column from top to bottom. "
            "Preserve section headings (Summary, Experience, Education, Skills, Projects, Certifications), "
            "exact email addresses, phone numbers, dates, company names, metrics, and URLs. "
            "Output ONLY the plain text transcription without markdown fences or commentary."
        )

        def _invoke():
            kwargs: dict[str, Any] = {
                "model": self.settings.vision_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                            },
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 2048,
            }
            if "localhost" in self.settings.vision_base_url or "127.0.0.1" in self.settings.vision_base_url:
                kwargs["extra_body"] = {"keep_alive": "10m", "options": {"repeat_penalty": 1.15}}
            return self._vision_client.chat.completions.create(**kwargs)

        t0 = time.perf_counter()
        resp = self._call_with_retry(_invoke)
        dt = time.perf_counter() - t0

        content = (resp.choices[0].message.content or "").strip()
        self.usage.vision_calls += 1
        self.usage.vision_latency_s += dt
        if resp.usage:
            self.usage.vision_prompt_tokens += resp.usage.prompt_tokens or 0
            self.usage.vision_completion_tokens += resp.usage.completion_tokens or 0
        return content

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Compute L2-normalized dense embeddings via OpenAI-compatible /v1/embeddings."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        all_vecs: list[list[float]] = []
        # Truncate overly long inputs safely for 2048-token embedding models like nomic-embed-text
        safe_texts = [t[:4500] if len(t) > 4500 else (t if t.strip() else "empty") for t in texts]

        for i in range(0, len(safe_texts), batch_size):
            batch = safe_texts[i : i + batch_size]

            def _invoke(b=batch):
                return self._embed_client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=b,
                )

            t0 = time.perf_counter()
            resp = self._call_with_retry(_invoke)
            dt = time.perf_counter() - t0

            self.usage.embedding_calls += 1
            self.usage.embedding_latency_s += dt
            if resp.usage and resp.usage.total_tokens:
                self.usage.embedding_tokens += resp.usage.total_tokens

            # OpenAI spec returns items with index; sort to preserve order
            items = sorted(resp.data, key=lambda d: d.index)
            for item in items:
                all_vecs.append(item.embedding)

        mat = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms
