"""Groq LLM client wrapper with latency measurement, audit logging, and failure capture."""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Tuple

from src.config import settings
from src.monitoring.ledger import MonitoringLedger

logger = logging.getLogger(__name__)


class LoggedLLMClient:
    """Invokes Groq chat completions and logs every success/failure to MonitoringLedger."""

    def __init__(self, ledger: MonitoringLedger) -> None:
        self.ledger = ledger
        self.model = settings.groq_model
        self._client = None
        if settings.has_groq:
            try:
                from groq import Groq

                self._client = Groq(api_key=settings.groq_api_key)
            except Exception as exc:
                logger.warning("Failed to initialize Groq client: %s", exc)
                self._client = None

    def generate_with_fallback(
        self,
        run_id: str,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
        temperature: float = 0.3,
        max_tokens: int = 600,
    ) -> Tuple[str, str]:
        """Return (text, source) where source is 'groq' or 'fallback'."""
        full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"

        if self._client is None:
            fallback_text = fallback_fn()
            self.ledger.log_agent_failure(
                run_id=run_id,
                agent_name=agent_name,
                prompt=full_prompt,
                error="GROQ_API_KEY not configured; using deterministic fallback.",
                fallback_used=True,
            )
            self.ledger.log_agent_call(
                run_id=run_id,
                agent_name=agent_name,
                prompt=full_prompt,
                response=fallback_text,
                latency_ms=0.0,
                status="fallback_no_key",
                model="deterministic_template",
            )
            return fallback_text, "fallback"

        t0 = time.perf_counter()
        try:
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content: Optional[str] = completion.choices[0].message.content
            if not content or not content.strip():
                raise ValueError("Groq returned empty completion text.")
            text = content.strip()
            self.ledger.log_agent_call(
                run_id=run_id,
                agent_name=agent_name,
                prompt=full_prompt,
                response=text,
                latency_ms=latency_ms,
                status="success",
                model=self.model,
            )
            return text, "groq"
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = str(exc)
            logger.warning("Groq call failed in %s (%s); using fallback.", agent_name, err_msg)
            fallback_text = fallback_fn()
            self.ledger.log_agent_failure(
                run_id=run_id,
                agent_name=agent_name,
                prompt=full_prompt,
                error=err_msg,
                fallback_used=True,
            )
            self.ledger.log_agent_call(
                run_id=run_id,
                agent_name=agent_name,
                prompt=full_prompt,
                response=fallback_text,
                latency_ms=latency_ms,
                status="failed_fallback",
                model=self.model,
            )
            return fallback_text, "fallback"
