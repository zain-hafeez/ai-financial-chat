# src/utils/llm_router.py
# Module 2 — LLM Router
#
# Single entry point for ALL LLM calls in this project.
# Primary provider: Groq (fast inference, free tier)
# Fallback provider: OpenAI GPT-4o-mini (when Groq rate-limits or fails)
#
# Usage from any other module:
#   from src.utils.llm_router import get_llm
#   llm = get_llm('sql')           # or 'stats', 'routing', 'explanation', 'general'
#   response = llm.invoke("your prompt here")

# src/utils/llm_router.py

import logging
import os
from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from src.utils.config import GROQ_API_KEY, OPENAI_API_KEY

logger = logging.getLogger(__name__)

# ── Model name constants ────────────────────────────────────────────────────
GROQ_REASONING   = "llama-3.3-70b-versatile"
GROQ_EXPLANATION = "llama-3.3-70b-versatile"
OPENAI_FALLBACK  = "gpt-4o-mini"


def get_llm(task: str = "general") -> BaseChatModel:
    """
    Returns Groq model if available, otherwise falls back to OpenAI.
    Works both locally (.env) and on Hugging Face (Secrets).
    """
    groq_model = GROQ_EXPLANATION if task == "explanation" else GROQ_REASONING

    try:
        # 🔑 Read key dynamically (HF-safe) with fallback to local config
        groq_key = os.getenv("GROQ_API_KEY") or GROQ_API_KEY

        if not groq_key:
            raise ValueError("GROQ_API_KEY not set")

        return ChatGroq(
            model=groq_model,
            api_key=groq_key,
            temperature=0,
            max_retries=2,
        )

    except Exception as e:
        logger.warning(
            "Groq unavailable for task=%s (reason: %s). Falling back to OpenAI.",
            task,
            str(e),
        )
        return _get_openai_fallback()


def _get_openai_fallback() -> BaseChatModel:
    """
    OpenAI fallback (also HF-safe)
    """
    openai_key = os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY

    if not openai_key:
        raise RuntimeError(
            "No LLM keys found. Set GROQ_API_KEY or OPENAI_API_KEY."
        )

    return ChatOpenAI(
        model=OPENAI_FALLBACK,
        api_key=openai_key,
        temperature=0,
        max_retries=2,
    )