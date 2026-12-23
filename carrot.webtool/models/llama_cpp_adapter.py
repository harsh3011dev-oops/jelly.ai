"""
PROJECT NOVA - llama.cpp Server Adapter
=====================================
Implements BaseLLMAdapter against llama.cpp's OpenAI-compatible HTTP server (`llama-server`).
Allows running fine-tuned Qwen2.5-1.5B-Instruct Q4_K_M GGUF on Raspberry Pi 5 without Ollama.
"""

import json
import logging
import re
from typing import Any, Dict, Generator, List, Optional, Type, TypeVar

import requests
from pydantic import BaseModel

from config import settings
from core.base_model import BaseLLMAdapter

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger("nova.llama_cpp")


class LlamaCppAdapter(BaseLLMAdapter):
    """HTTP client adapter for llama.cpp `llama-server` (/v1/chat/completions)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 60,
    ):
        self.model_name = model_name or settings.SYNTHESIS_MODEL
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.call_stats: List[Dict[str, Any]] = []

    def reset_call_stats(self) -> None:
        self.call_stats = []

    def _chat_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if repetition_penalty is not None:
            payload["repeat_penalty"] = repetition_penalty
        import time as _time
        t0 = _time.monotonic()
        resp = self.session.post(self._chat_url(), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        self.call_stats.append({
            "kind": "chat",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _compact_schema_hint(response_model: Type[T]) -> str:
        """
        Builds a compact flat JSON template for small SLMs (1.5B), avoiding huge
        nested `$defs` schemas that weak models echo back verbatim until truncation.
        """
        from enum import Enum
        import typing

        lines = ["{"]
        fields = list(response_model.model_fields.items())
        for idx, (fname, finfo) in enumerate(fields):
            ann = finfo.annotation
            origin = typing.get_origin(ann)
            args = typing.get_args(ann)
            # Unwrap Optional[...]
            if origin is typing.Union and type(None) in args:
                non_none = [a for a in args if a is not type(None)]
                if non_none:
                    ann = non_none[0]
                    origin = typing.get_origin(ann)

            if isinstance(ann, type) and issubclass(ann, Enum):
                opts = " | ".join(f'"{m.value}"' for m in ann)
                val = opts
            elif ann is bool:
                val = "true | false"
            elif ann is float or ann is int:
                val = "0.9"
            elif origin is list:
                val = "[]"
            else:
                val = '"..."'

            comma = "," if idx < len(fields) - 1 else ""
            lines.append(f'  "{fname}": {val}{comma}')
        lines.append("}")
        return "\n".join(lines)

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> T:
        template_hint = self._compact_schema_hint(response_model)
        schema_instruction = (
            "\n\nCRITICAL INSTRUCTION: Respond ONLY with ONE valid JSON object filling in values for these exact keys "
            "(do NOT copy schema definitions or `$defs`, no markdown, no extra text):\n"
            f"{template_hint}"
        )
        full_system = (system_prompt or "") + schema_instruction

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, full_system),
            "temperature": temperature,
            "max_tokens": min(settings.MAX_TOKENS_ROUTER, 256),
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        import time as _time
        t0 = _time.monotonic()
        resp = self.session.post(self._chat_url(), json=payload, timeout=self.timeout)
        resp.raise_for_status()
        rj = resp.json()
        usage = rj.get("usage") or {}
        self.call_stats.append({
            "kind": "structured",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        raw_content = rj["choices"][0]["message"]["content"].strip()

        cleaned = self._extract_json_text(raw_content)
        try:
            parsed = json.loads(cleaned)
            if "$defs" in parsed and "primary_route" not in parsed:
                raise ValueError("Model echoed JSON schema $defs instead of instance JSON")
            return response_model.model_validate(parsed)
        except Exception as err:
            logger.warning(f"First JSON validation failed: {err}. Attempting single repair pass.")
            repair_prompt = (
                f"Output ONLY a valid JSON instance (no $defs, no prose) for this user query:\n{prompt}\n\n"
                f"Use these exact keys:\n{template_hint}"
            )
            retry_payload: Dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": repair_prompt}],
                "temperature": 0.0,
                "max_tokens": min(settings.MAX_TOKENS_ROUTER, 256),
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            retry_resp = self.session.post(self._chat_url(), json=retry_payload, timeout=self.timeout)
            retry_resp.raise_for_status()
            retry_cleaned = self._extract_json_text(retry_resp.json()["choices"][0]["message"]["content"].strip())
            return response_model.model_validate(json.loads(retry_cleaned))

    def generate_minimal_route(self, query: str) -> Dict[str, Any]:
        """Cheap Tier-1 mode (a): GBNF grammar-constrained JSON {r, t} on llama-server."""
        import time as _time
        t0 = _time.monotonic()
        sys_p = (
            "Classify the user query into compact JSON ONLY: "
            '{"r":"INTERNAL_LLM"|"WEB_SEARCH"|"COLLEGE"|"INTERNAL_RAG","t":0|1}. '
            "COLLEGE only for PIET Panipat college/faculty/fees; "
            "WEB_SEARCH t=1 for live news/weather/prices/scores/current officeholders; "
            "WEB_SEARCH t=0 for public-figure biographies/empirical external facts; "
            "INTERNAL_RAG for user files; INTERNAL_LLM otherwise."
        )
        gbnf = r'root ::= "{\"r\":\"" ("INTERNAL_LLM" | "WEB_SEARCH" | "COLLEGE" | "INTERNAL_RAG") "\",\"t\":" [01] "}"'
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._build_messages(query, sys_p),
            "temperature": 0.0,
            "max_tokens": 20,
            "grammar": gbnf,
            "stream": False,
        }
        try:
            resp = self.session.post(self._chat_url(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except Exception:
            payload.pop("grammar", None)
            payload["response_format"] = {"type": "json_object"}
            resp = self.session.post(self._chat_url(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
        rj = resp.json()
        usage = rj.get("usage") or {}
        self.call_stats.append({
            "kind": "minimal_json",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        raw = rj["choices"][0]["message"]["content"].strip()
        try:
            obj = json.loads(self._extract_json_text(raw))
            return {"r": str(obj.get("r", "WEB_SEARCH")), "t": bool(int(obj.get("t", 0)))}
        except Exception:
            return {"r": "WEB_SEARCH", "t": False}

    def score_route_forward(self, query: str) -> Dict[str, Any]:
        """Cheap Tier-1 mode (b): 1-token GBNF-constrained classification (A/B/C/D/E)."""
        import time as _time
        t0 = _time.monotonic()
        sys_p = (
            "Pick ONE label (A/B/C/D/E) for the user query.\n"
            "A = INTERNAL_LLM (casual chat, coding, math, static concepts/science)\n"
            "B = WEB_SEARCH live (latest news, weather, live scores, today's prices, current officeholders)\n"
            "C = WEB_SEARCH static (public figures, who is/was a person, external biographies/world facts)\n"
            "D = COLLEGE (PIET Panipat college, faculty, departments, hostel, fees, admissions)\n"
            "E = INTERNAL_RAG (user's uploaded file, PDF, notes, attachment)\n"
            "Reply with ONLY one letter A, B, C, D, or E."
        )
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._build_messages(f"Query: {query}", sys_p),
            "temperature": 0.0,
            "max_tokens": 1,
            "grammar": 'root ::= [ABCDE]',
            "stream": False,
        }
        try:
            resp = self.session.post(self._chat_url(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except Exception:
            payload.pop("grammar", None)
            resp = self.session.post(self._chat_url(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
        rj = resp.json()
        usage = rj.get("usage") or {}
        self.call_stats.append({
            "kind": "forward_score",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        lbl = (rj["choices"][0]["message"]["content"] or "C").strip().upper()[:1]
        choice_map = {
            "A": ("INTERNAL_LLM", False),
            "B": ("WEB_SEARCH", True),
            "C": ("WEB_SEARCH", False),
            "D": ("COLLEGE", False),
            "E": ("INTERNAL_RAG", False),
        }
        r_s, t_b = choice_map.get(lbl, ("WEB_SEARCH", False))
        return {"r": r_s, "t": t_b, "label": lbl}

    @staticmethod
    def _extract_json_text(raw_content: str) -> str:
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw_content)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
        return re.sub(r",\s*([\]}])", r"\1", cleaned)

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        repetition_penalty: Optional[float] = None,
    ) -> Generator[str, None, None]:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if repetition_penalty is not None:
            payload["repeat_penalty"] = repetition_penalty
        with self.session.post(self._chat_url(), json=payload, stream=True, timeout=self.timeout) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
                except json.JSONDecodeError:
                    continue

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError("Embeddings are disabled in BM25-first v1 (nova plan.md WP1).")

