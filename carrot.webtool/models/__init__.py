"""LLM backend factory for Project NOVA (llama.cpp OpenAI server default, Ollama optional)."""

from typing import Optional

from config import settings
from core.base_model import BaseLLMAdapter
from models.llama_cpp_adapter import LlamaCppAdapter


def get_llm(role: str = "synthesis", backend: Optional[str] = None) -> BaseLLMAdapter:
    active_backend = (backend or settings.LLM_BACKEND or "llama_cpp").strip().lower()
    model_name = settings.ROUTER_MODEL if role == "router" else settings.SYNTHESIS_MODEL
    if active_backend == "hf":
        from models.hf_adapter import HFAdapter

        return HFAdapter()
    if active_backend == "ollama":
        from models.ollama_adapter import OllamaAdapter

        return OllamaAdapter(model_name=model_name, base_url=settings.OLLAMA_BASE_URL)
    return LlamaCppAdapter(model_name=model_name, base_url=settings.LLM_BASE_URL)


__all__ = ["LlamaCppAdapter", "get_llm"]
