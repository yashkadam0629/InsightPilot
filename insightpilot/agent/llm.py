"""Optional LLM narrator (Anthropic or any OpenAI-compatible endpoint, incl. local models).

The LLM never sees raw data and never computes: it gets the question and the cited facts,
and rewrites the brief for a business reader. The verifier then checks every number it
wrote against those facts; if one does not match, the graph retries once and otherwise
falls back to the template brief.

    INSIGHTPILOT_LLM=anthropic  ANTHROPIC_API_KEY=...  INSIGHTPILOT_MODEL=...
    INSIGHTPILOT_LLM=openai     OPENAI_API_KEY=...     OPENAI_BASE_URL=http://localhost:11434/v1
"""
from __future__ import annotations

import json
import os

import httpx

PROMPT = """You are a marketing analytics lead writing for a CMO.
Question: {question}

Facts (the ONLY numbers you may use; copy them exactly, percentages may be written as e.g. 54.6%):
{facts}

Template brief (accurate but dry):
{template}

Rewrite the brief in at most 5 sentences: lead with the answer, then the evidence, then the one action
that matters most. Do not introduce any number, channel, region or claim that is not in the facts."""


def make_narrator(provider: str | None = None, model: str | None = None, http: httpx.Client | None = None):
    provider = provider or os.getenv("INSIGHTPILOT_LLM")
    if not provider:
        return None
    model = model or os.getenv("INSIGHTPILOT_MODEL", "claude-sonnet-4-5" if provider == "anthropic" else "gpt-4o-mini")
    client = http or httpx.Client(timeout=60)

    def narrate(question, answer) -> str:
        facts = {k: {"label": f.label, "value": f.value} for k, f in answer.facts.items() if not isinstance(f.value, (list, dict))}
        msg = PROMPT.format(question=question, facts=json.dumps(facts, indent=1, default=str), template=answer.narrative)
        if provider == "anthropic":
            r = client.post("https://api.anthropic.com/v1/messages",
                            headers={"x-api-key": os.getenv("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"},
                            json={"model": model, "max_tokens": 600, "messages": [{"role": "user", "content": msg}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"]).strip()
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        r = client.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"},
                        json={"model": model, "messages": [{"role": "user", "content": msg}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    return narrate
