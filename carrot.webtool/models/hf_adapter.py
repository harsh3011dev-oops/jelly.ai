"""
PROJECT NOVA - In-Process HuggingFace Adapter
=============================================
Implements BaseLLMAdapter directly over a local HF Transformers causal LM (+ optional PEFT LoRA),
allowing full NOVA pipeline execution on unconverted SFT checkpoints (e.g., v2.2r2 checkpoint-600)
without needing GGUF compression first.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Generator, List, Optional, Type, TypeVar

import torch
from pydantic import BaseModel

from config import settings
from core.base_model import BaseLLMAdapter
from models.llama_cpp_adapter import LlamaCppAdapter

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger("nova.hf")


class HFAdapter(BaseLLMAdapter):
    """HuggingFace Transformers (+ optional PEFT LoRA) backend implementing BaseLLMAdapter."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        adapter_path: Optional[str] = None,
        device_map: str = "auto",
    ):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path or settings.HF_BASE_MODEL_PATH
        self.adapter_path = adapter_path if adapter_path is not None else settings.HF_ADAPTER_PATH
        self.model_name = self.adapter_path or self.model_path

        tok_src = self.adapter_path or self.model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        base = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map=device_map,
            use_kernels=False,
        )
        if self.adapter_path:
            self.model = PeftModel.from_pretrained(base, self.adapter_path).merge_and_unload()
        else:
            self.model = base
        self.model.eval()
        self.call_stats: List[Dict[str, Any]] = []

    def reset_call_stats(self) -> None:
        self.call_stats = []

    def _run_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 450,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        import time as _time
        t0 = _time.monotonic()
        prompt_txt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer([prompt_txt], return_tensors="pt").to(self.model.device)
        prompt_toks = int(enc["input_ids"].shape[1])
        gen_kwargs: Dict[str, Any] = {
            **enc,
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            if repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = repetition_penalty
        with torch.no_grad():
            out = self.model.generate(**gen_kwargs)
        gen_ids = out[0][prompt_toks:]
        self.call_stats.append({
            "kind": "chat",
            "prompt_tokens": prompt_toks,
            "completion_tokens": int(gen_ids.shape[0]),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def generate_minimal_route(self, query: str) -> Dict[str, Any]:
        """Cheap Tier-1 mode (a): constrained minimal JSON {r, t} (~12 generated tokens)."""
        sys_p = (
            "Classify the user query into compact JSON ONLY: "
            '{"r":"INTERNAL_LLM"|"WEB_SEARCH"|"COLLEGE"|"INTERNAL_RAG","t":0|1}. '
            "Use COLLEGE only for PIET Panipat college/faculty/fees; "
            "WEB_SEARCH with t=1 for live news/weather/prices/scores/current officeholders; "
            "WEB_SEARCH with t=0 for public-figure biographies/empirical external facts; "
            "INTERNAL_RAG for user-uploaded files; INTERNAL_LLM otherwise."
        )
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": query}]
        raw = self._run_chat(msgs, temperature=0.0, max_tokens=20)
        cleaned = LlamaCppAdapter._extract_json_text(raw)
        try:
            obj = json.loads(cleaned)
            return {"r": str(obj.get("r", "WEB_SEARCH")), "t": bool(int(obj.get("t", 0)))}
        except Exception:
            # Regex salvage if truncated
            m_r = __import__("re").search(r"(INTERNAL_LLM|WEB_SEARCH|COLLEGE|INTERNAL_RAG)", raw)
            m_t = __import__("re").search(r'"t"\s*:\s*([01]|true|false)', raw, __import__("re").I)
            route_v = m_r.group(1) if m_r else "WEB_SEARCH"
            ts_v = m_t.group(1).lower() in {"1", "true"} if m_t else False
            return {"r": route_v, "t": ts_v}

    def score_route_forward(self, query: str) -> Dict[str, Any]:
        """Cheap Tier-1 mode (b): SINGLE forward pass over 5 single-token route labels (0 tokens generated)."""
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
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Query: {query}"}]
        prompt_txt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer([prompt_txt], return_tensors="pt").to(self.model.device)
        ptok = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            logits = self.model(**enc, use_cache=False).logits[0, -1, :]
        choice_map = {
            "A": ("INTERNAL_LLM", False),
            "B": ("WEB_SEARCH", True),
            "C": ("WEB_SEARCH", False),
            "D": ("COLLEGE", False),
            "E": ("INTERNAL_RAG", False),
        }
        best_lbl = "C"
        best_score = float("-inf")
        for lbl in choice_map:
            # Take best among bare token and space-prefixed token so BPE spacing never drops a candidate
            cand_scores = []
            for txt in (lbl, f" {lbl}"):
                ids = self.tokenizer.encode(txt, add_special_tokens=False)
                if len(ids) == 1:
                    cand_scores.append(float(logits[ids[0]].item()))
            if cand_scores:
                sc = max(cand_scores)
                if sc > best_score:
                    best_score = sc
                    best_lbl = lbl
        route_s, ts_b = choice_map[best_lbl]
        self.call_stats.append({
            "kind": "forward_score",
            "prompt_tokens": ptok,
            "completion_tokens": 0,
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        return {"r": route_s, "t": ts_b, "label": best_lbl}

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        msgs = LlamaCppAdapter._build_messages(prompt, system_prompt)
        return self._run_chat(msgs, temperature=temperature, max_tokens=max_tokens, repetition_penalty=repetition_penalty)

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> T:
        template_hint = LlamaCppAdapter._compact_schema_hint(response_model)
        schema_instruction = (
            "\n\nCRITICAL INSTRUCTION: Respond ONLY with ONE valid JSON object filling in values for these exact keys "
            "(do NOT copy schema definitions or `$defs`, no markdown, no extra text):\n"
            f"{template_hint}"
        )
        full_system = (system_prompt or "") + schema_instruction
        msgs = LlamaCppAdapter._build_messages(prompt, full_system)
        raw = self._run_chat(msgs, temperature=temperature, max_tokens=min(settings.MAX_TOKENS_ROUTER, 256))
        cleaned = LlamaCppAdapter._extract_json_text(raw)
        try:
            parsed = json.loads(cleaned)
            if "$defs" in parsed and "primary_route" not in parsed:
                raise ValueError("Model echoed JSON schema $defs instead of instance JSON")
            return response_model.model_validate(parsed)
        except Exception as err:
            logger.warning(f"HF structured JSON validation failed: {err}. Attempting single repair pass.")
            repair_prompt = (
                f"Output ONLY a valid JSON instance (no $defs, no prose) for this user query:\n{prompt}\n\n"
                f"Use these exact keys:\n{template_hint}"
            )
            retry_raw = self._run_chat(
                [{"role": "user", "content": repair_prompt}],
                temperature=0.0,
                max_tokens=min(settings.MAX_TOKENS_ROUTER, 256),
            )
            return response_model.model_validate(json.loads(LlamaCppAdapter._extract_json_text(retry_raw)))

    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        repetition_penalty: Optional[float] = None,
    ) -> Generator[str, None, None]:
        text = self.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
        )
        if text:
            yield text

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError("Embeddings are disabled in BM25-first v1.")
