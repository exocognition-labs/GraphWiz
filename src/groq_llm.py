"""
Groq LLM Client
===============
OpenAI-compatible client pointed at the Groq API.

Free tier: 14,400 req/day — no credit card needed.
Get your key at: https://console.groq.com/keys

Model roles:
  Classifier  → llama-3.1-8b-instant    (fastest, query parsing)
  SPARQL Gen  → qwen-qwq-32b            (reasoning, SPARQL construction)
  Synthesis   → llama-3.3-70b-versatile (best answer quality)
"""

import os
import time
from typing import List, Dict, Optional, Generator
from openai import OpenAI


GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqLLM:
    """LLM client backed by the Groq API (OpenAI-compatible interface)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found. "
                "Set the environment variable or pass api_key= directly. "
                "Get a free key at: https://console.groq.com/keys"
            )

        # Explicit per-request timeout + bounded SDK retries so a stalled
        # Groq call fails fast instead of blocking the request for the SDK's
        # 600s default (which on a shared Space IP looks like a hung spinner).
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=GROQ_BASE_URL,
            timeout=45.0,
            max_retries=2,
        )
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens

        self.total_requests      = 0
        self.successful_requests = 0

        print(f"[INFO] GroqLLM ready — model: {self.model}")

    # ── Core generation ───────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 2,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        self.total_requests += 1
        last_error = ""

        # NOTE: the OpenAI client already retries internally (max_retries=2)
        # with a 45s per-request timeout. Keep this outer loop short so the two
        # don't multiply into minutes — one extra outer attempt is plenty.
        for attempt in range(max_retries):
            _t0 = time.time()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature if temperature is not None else self.temperature,
                    max_tokens=max_tokens or self.max_tokens,
                    top_p=1,
                )
                self.successful_requests += 1
                print(f"[TIME] Groq {self.model} generate ok in "
                      f"{time.time() - _t0:.2f}s (attempt {attempt + 1})",
                      flush=True)
                return response.choices[0].message.content

            except Exception as e:
                last_error = str(e)
                print(f"[WARN] Groq API error after {time.time() - _t0:.2f}s "
                      f"(attempt {attempt + 1}/{max_retries}): {last_error}",
                      flush=True)
                if self._is_retryable(e) and attempt < max_retries - 1:
                    wait = self._backoff_seconds(e, attempt)
                    print(f"[WAIT] Sleeping {wait}s before retry…", flush=True)
                    time.sleep(wait)
                    continue
                return f"Error generating response: {last_error}"

        return f"Error: max retries ({max_retries}) exceeded. Last error: {last_error}"

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> Generator[str, None, None]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        self.total_requests += 1

        for attempt in range(max_retries):
            try:
                stream = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature if temperature is not None else self.temperature,
                    max_tokens=max_tokens or self.max_tokens,
                    top_p=1,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield delta.content
                self.successful_requests += 1
                return

            except Exception as e:
                error_msg = str(e)
                print(f"[WARN] Groq API stream error (attempt {attempt + 1}): {error_msg}")
                if self._is_retryable(e) and attempt < max_retries - 1:
                    wait = self._backoff_seconds(e, attempt)
                    print(f"[WAIT] Sleeping {wait}s before retry…")
                    time.sleep(wait)
                    continue
                yield f"Error generating response: {error_msg}"
                return

    # ── High-level helpers ────────────────────────────────────────────────────

    def generate_with_citations(
        self,
        question: str,
        contexts: List[Dict],
        max_contexts: int = 5,
    ) -> Dict:
        """Generate a cited answer from retrieved context chunks (Wikipedia-only fallback path)."""
        context_texts, citations = [], []

        for i, ctx in enumerate(contexts[:max_contexts], 1):
            context_texts.append(f"[{i}] {ctx['text']}")
            citations.append({
                "id":              i,
                "source":          ctx.get("source_title", "Unknown"),
                "url":             ctx.get("source_url", ""),
                "vrti_uri":        ctx.get("vrti_uri", ""),
                "relevance_score": ctx.get("combined_score", 0.0),
                "source_type":     ctx.get("source_type", "wikipedia"),
            })

        system_prompt = (
            "You are a world-class expert on Irish history, culture, biography, and geography. "
            "Answer questions accurately and comprehensively using ONLY the provided context.\n\n"
            "SOURCES:\n"
            "- Wikipedia: narrative background\n"
            "- VRTI-KG (Dictionary of Irish Biography): authoritative biographical source\n\n"
            "REQUIREMENTS:\n"
            "1. Answer completely — never truncate\n"
            "2. Open biographical answers by stating who the person was and why they matter\n"
            "3. Include birth/death dates, places, achievements, historical significance\n"
            "4. Use inline citations [1], [2], etc. for every significant fact\n"
            "5. Only cite sources directly relevant to the question\n"
            "6. Aim for 3–5 paragraphs for major biographical questions\n"
            "7. Acknowledge gaps: \"the sources do not specify…\""
        )

        user_prompt = (
            f"Knowledge sources:\n\n{chr(10).join(context_texts)}\n\n"
            f"---\nQuestion: {question}\n\n"
            "Provide a comprehensive, accurate, well-structured answer with inline citations."
        )

        answer = self.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=2048,
        )

        return {
            "answer":            answer,
            "citations":         citations,
            "num_contexts_used": len(context_texts),
        }

    def generate_community_summary(self, community_data: Dict) -> str:
        """Generate a 2–3 sentence natural-language summary for a GraphRAG community."""
        top_entities = [e["entity"] for e in community_data.get("top_entities", [])[:10]]
        sources      = community_data.get("sources", [])[:5]
        text_sample  = community_data.get("combined_text_sample", "")

        prompt = (
            f"Analyse this cluster of related Wikipedia content about Ireland "
            f"and write a concise 2–3 sentence summary.\n\n"
            f"Key Topics: {', '.join(top_entities)}\n"
            f"Main Articles: {', '.join(sources)}\n"
            f"Sample Text: {text_sample[:500]}\n\n"
            "Summary:"
        )

        return self.generate(
            prompt=prompt,
            system_prompt="You are an expert at summarising Irish historical content.",
            temperature=0.3,
            max_tokens=150,
        )

    # ── Stats / compat ────────────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        total = self.total_requests
        rate  = (self.successful_requests / total * 100) if total else 0
        return {
            "total_requests":      total,
            "successful_requests": self.successful_requests,
            "failed_requests":     total - self.successful_requests,
            "success_rate":        f"{rate:.1f}%",
            "model":               self.model,
        }

    def reset_failed_keys(self):
        """No-op — kept for call-site compatibility."""
        pass

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        s = str(error).lower()
        return any(kw in s for kw in [
            "rate limit", "ratelimit", "429", "too many requests",
            "500", "502", "503", "504", "timeout", "connection",
        ])

    @staticmethod
    def _is_rate_limit(error: Exception) -> bool:
        s = str(error).lower()
        return any(kw in s for kw in ["rate limit", "ratelimit", "429", "too many requests"])

    @staticmethod
    def _backoff_seconds(error: Exception, attempt: int) -> float:
        """Exponential backoff tuned for an INTERACTIVE app.

        The old schedule slept 10s → 30s → 60s on rate-limits, which is the
        main reason answers sometimes took the best part of a minute. Groq
        429s usually clear within a few seconds, so short waits win.
        """
        if GroqLLM._is_rate_limit(error):
            # 3s → 6s for rate-limit hits
            return min(3.0 * (2 ** attempt), 8.0)
        # 1s → 2s → 4s for other transient errors
        return min(1.0 * (2 ** attempt), 4.0)
