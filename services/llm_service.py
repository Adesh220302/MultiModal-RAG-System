"""
services/llm_service.py
========================
Handles all communication with the LLM provider (Groq or Mistral).

Key design decisions:
  - Strict grounding: the system prompt explicitly forbids hallucination.
  - Provider-agnostic interface: switch between Groq and Mistral via config.
  - Retry logic: simple retry on transient API errors.
  - Clear error responses instead of silent failures.
"""

import time
from typing import Optional

import requests

from core.config import (
    LLM_PROVIDER,
    GROQ_API_KEY,
    GROQ_API_URL,
    GROQ_MODEL,
    MISTRAL_API_KEY,
    MISTRAL_API_URL,
    MISTRAL_MODEL,
)
from core.logging import get_logger

logger = get_logger(__name__)

MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

# Groq llama3-8b-8192 has an 8192 token context window.
# We reserve ~1024 for the answer and ~500 for system prompt + question.
# So the context block is capped at ~6500 tokens ≈ ~5000 characters (safe estimate).
MAX_CONTEXT_CHARS = 5000


# ─────────────────────────────────────────────
# Strict Grounding System Prompt
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise document analysis assistant.
Your sole purpose is to answer questions based ONLY on the provided document context.

STRICT RULES — follow these without exception:
1. Answer ONLY using information present in the provided context.
2. Do NOT use any external knowledge, general knowledge, or assumptions.
3. Do NOT guess, infer, or extrapolate beyond what is explicitly stated.
4. If the answer is not present in the provided context, respond with exactly:
   "Not available in the document."
5. Always provide the page number citation when mentioning specific facts.
6. Keep your answer concise and factual.
7. If numbers or statistics are mentioned, quote them exactly as they appear.

Response format:
- Start with the direct answer.
- Follow with "Source: Page X" for each fact cited.
"""

USER_PROMPT_TEMPLATE = """Context from the document:
{context}

Question: {question}

Answer (based strictly on the context above):"""


class LLMService:
    """
    Calls the configured LLM (Groq or Mistral) with a strictly grounded prompt.
    """

    def __init__(self):
        self.provider = LLM_PROVIDER.lower()
        self._validate_config()

    def generate(self, question: str, context: str) -> str:
        """
        Generate a grounded answer from the LLM.

        Args:
            question: The user's question.
            context:  Formatted context string from the ContextBuilder.

        Returns:
            The LLM's answer string.
        """
        # ── Truncate context to avoid exceeding token limits ──────
        if len(context) > MAX_CONTEXT_CHARS:
            logger.warning(
                f"Context too long ({len(context)} chars), "
                f"truncating to {MAX_CONTEXT_CHARS} chars."
            )
            context = context[:MAX_CONTEXT_CHARS] + "\n\n[Context truncated due to length]"

        user_message = USER_PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if self.provider == "groq":
                    return self._call_groq(user_message)
                elif self.provider == "mistral":
                    return self._call_mistral(user_message)
                else:
                    raise ValueError(f"Unknown LLM provider: {self.provider}")

            except requests.exceptions.Timeout:
                logger.warning(f"LLM request timed out (attempt {attempt}/{MAX_RETRIES})")
            except requests.exceptions.ConnectionError:
                logger.warning(f"LLM connection error (attempt {attempt}/{MAX_RETRIES})")
            except requests.exceptions.HTTPError as e:
                # Log the full response body for 400 errors — very helpful for debugging
                error_body = ""
                if e.response is not None:
                    try:
                        error_body = e.response.json()
                    except Exception:
                        error_body = e.response.text
                logger.error(
                    f"LLM HTTP error {e.response.status_code if e.response is not None else '?'}: "
                    f"{error_body} (attempt {attempt}/{MAX_RETRIES})"
                )
            except Exception as e:
                logger.error(f"LLM call failed: {e} (attempt {attempt}/{MAX_RETRIES})")

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

        return "Unable to generate an answer due to a service error. Please try again."

    # ──────────────────────────────────────────
    # Provider-specific implementations
    # ──────────────────────────────────────────

    def _call_groq(self, user_message: str) -> str:
        """Call the Groq API (OpenAI-compatible endpoint)."""
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,    # Zero temperature for deterministic answers
            "max_tokens": 1024,
        }

        logger.debug(f"Calling Groq API (model={GROQ_MODEL})")
        response = requests.post(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        answer = data["choices"][0]["message"]["content"].strip()
        logger.debug(f"Groq response received ({len(answer)} chars)")
        return answer

    def _call_mistral(self, user_message: str) -> str:
        """Call the Mistral API."""
        headers = {
            "Authorization": f"Bearer {MISTRAL_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": MISTRAL_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
        }

        logger.debug(f"Calling Mistral API (model={MISTRAL_MODEL})")
        response = requests.post(
            MISTRAL_API_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        answer = data["choices"][0]["message"]["content"].strip()
        logger.debug(f"Mistral response received ({len(answer)} chars)")
        return answer

    # ──────────────────────────────────────────
    # Config validation
    # ──────────────────────────────────────────

    def _validate_config(self) -> None:
        """Warn early if required API keys are missing."""
        if self.provider == "groq" and not GROQ_API_KEY:
            logger.warning(
                "GROQ_API_KEY is not set. Set it in your .env file. "
                "Queries will fail without a valid key."
            )
        elif self.provider == "mistral" and not MISTRAL_API_KEY:
            logger.warning(
                "MISTRAL_API_KEY is not set. Set it in your .env file. "
                "Queries will fail without a valid key."
            )
        else:
            logger.info(f"LLM provider configured: {self.provider}")