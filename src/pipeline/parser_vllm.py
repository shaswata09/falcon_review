"""Use the remote Qwen3-32B vLLM endpoint as a "rule extractor" — strip away
the chatter, markdown fences, chain-of-thought etc. that cybersec-finetuned
LLMs typically emit so the syntactic / semantic / performance validators see
a single clean rule body.

Why a separate parser?
   - Foundation-Sec-8B, Lily-7B, ZySec-7B, Llama-Primus-Base, SecGPT,
     WhiteRabbitNeo (the cybersec set) are **not** tool-call / structured-
     output trained. They reply with prose around the rule.
   - The downstream validators (snort_syntax_checker, yara_syntax_checker,
     performance evaluators, semantic scorer) all accept ONLY a clean
     rule string. Feeding raw chatter in makes them throw or score nonsense.
   - A larger general-purpose chat model that IS good at strict text
     extraction (Qwen3-32B in this case) acts as a deterministic post-
     processor. Temperature 0; system prompt nails the output format.

Configuration is centralised here so notebooks just do:

    from src.pipeline.parser_vllm import VllmRuleParser
    parser = VllmRuleParser()
    clean = parser.parse_snort(noisy_llm_output)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Endpoint configuration — overridable via env vars at runtime.
# ---------------------------------------------------------------------------

PARSER_BASE_URL = os.environ.get("FALCON_PARSER_BASE_URL", "http://10.116.34.125:8002/v1")
PARSER_MODEL    = os.environ.get(
    "FALCON_PARSER_MODEL",
    "/home/student2/Agentra/models/Qwen/Qwen3-32B",
)
PARSER_API_KEY  = os.environ.get("FALCON_PARSER_API_KEY", "unused")


SNORT_SYSTEM_PROMPT = """You extract a single Snort rule from noisy text.

The user message may contain a Snort rule embedded in prose, markdown code
fences (```snort … ```), or surrounded by chain-of-thought.

Rules:
- Return ONLY the Snort rule body. One rule, no commentary, no fences,
  no markdown, no thinking tags, no "Here's the rule:" preface.
- A Snort rule starts with one of: alert, drop, reject, pass, log, sdrop.
- It must end with a closing parenthesis.
- If multiple Snort rules are present, return the first complete one.
- If no Snort rule is found, return the literal string: NO_RULE_FOUND
- Do not invent or reformat the rule. Output it byte-for-byte as in the
  source (with any line continuations collapsed to a single line)."""

YARA_SYSTEM_PROMPT = """You extract a single YARA rule from noisy text.

The user message may contain a YARA rule embedded in prose, markdown code
fences (```yara … ```), or surrounded by chain-of-thought.

Rules:
- Return ONLY the YARA rule body — the full `rule <name> { … }` block,
  including any preceding `import` statements that are part of the rule.
  No commentary, no fences, no markdown, no "Here's the rule:" preface.
- If multiple YARA rules are present, return the first complete one.
- If no YARA rule is found, return the literal string: NO_RULE_FOUND
- Do not invent or reformat the rule. Preserve original whitespace and
  string definitions exactly."""


# Heuristic post-cleanup — the parser is usually clean but sometimes leaks
# fence markers or "Here's the rule:" preambles. We strip those here as
# belt-and-braces; the validators are sensitive to junk on either side.

_FENCE_RE         = re.compile(r"^```\w*\s*|\s*```$", re.MULTILINE)
_PREAMBLE_RE      = re.compile(r"^(here'?s|sure|certainly|the|extracted)[^\n]*\n", re.IGNORECASE)
_THINK_TAG_RE     = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _post_clean(text: str) -> str:
    text = _THINK_TAG_RE.sub("", text)
    text = _FENCE_RE.sub("", text)
    text = _PREAMBLE_RE.sub("", text.strip())
    return text.strip()


# ---------------------------------------------------------------------------
# Result wrapper
# ---------------------------------------------------------------------------

@dataclass
class ParseResult:
    rule: str           # the extracted rule body (or "" if NO_RULE_FOUND)
    raw_response: str   # whatever the parser returned, pre-clean
    ok: bool            # True iff a non-empty rule was extracted
    latency_ms: float   # wall-clock time of the API call


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class VllmRuleParser:
    """Thin OpenAI-API client wrapping the remote rule-extractor vLLM."""

    def __init__(
        self,
        base_url: str = PARSER_BASE_URL,
        model: str = PARSER_MODEL,
        api_key: str = PARSER_API_KEY,
        timeout: int = 90,
    ) -> None:
        # Lazy import so importing this module doesn't require `openai`
        # everywhere in the codebase.
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "The 'openai' package is required. Install via "
                "`pip install openai>=1.0`."
            ) from e
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.base_url = base_url

    # ---- internals ------------------------------------------------------

    def _chat(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        import time
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency_ms = (time.time() - t0) * 1000
        return resp.choices[0].message.content or "", latency_ms

    # ---- public API -----------------------------------------------------

    def parse_snort(self, noisy_text: str) -> ParseResult:
        raw, latency = self._chat(SNORT_SYSTEM_PROMPT, noisy_text)
        cleaned = _post_clean(raw)
        ok = bool(cleaned) and cleaned != "NO_RULE_FOUND"
        return ParseResult(rule=cleaned if ok else "", raw_response=raw, ok=ok, latency_ms=latency)

    def parse_yara(self, noisy_text: str) -> ParseResult:
        raw, latency = self._chat(YARA_SYSTEM_PROMPT, noisy_text)
        cleaned = _post_clean(raw)
        ok = bool(cleaned) and cleaned != "NO_RULE_FOUND"
        return ParseResult(rule=cleaned if ok else "", raw_response=raw, ok=ok, latency_ms=latency)

    def ping(self) -> str:
        """Trivial connectivity check — returns the model's reply to 'ping'."""
        raw, _ = self._chat("You reply with exactly one word.", "ping", max_tokens=8)
        return raw.strip()
