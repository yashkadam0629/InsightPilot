"""Grounding check for an analyst answer.

  F1 unknown_call     a fact cites a tool call that was never made
  F2 bad_path         the cited path does not exist in that result
  F3 value_mismatch   the fact's value differs from the tool output
  F4 bad_derivation   a derived fact depends on a fact that does not exist
  N1 unsupported_number  a number in the narrative matches no fact (as written, as a %, or rounded)
"""
from __future__ import annotations

import re

from .paths import PathError, resolve

ALLOWED_CONSTANTS = {10.0, 13.0, 26.0, 50.0, 70.0, 100.0}
_NUM = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?")


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
    return a == b


def _numbers(facts):
    out = []
    for f in facts.values():
        v = f.value
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out.append(float(v))
    return out


def _matches(token: str, values) -> bool:
    s = token.replace(",", "").lstrip("+")
    x = float(s)
    dec = len(s.split(".")[1]) if "." in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-9
    for v in values:
        for cand in (v, 100 * v):
            if abs(abs(x) - abs(cand)) <= max(tol, 1e-9 * abs(cand)):
                return True
    return False


def verify(answer, calls: dict) -> list[dict]:
    """calls: {call_id: result}"""
    issues = []
    for k, f in answer.facts.items():
        if f.call_id is not None:
            if f.call_id not in calls:
                issues.append({"code": "unknown_call", "fact": k, "msg": f"{k} cites {f.call_id}, never called"})
                continue
            try:
                v = resolve(calls[f.call_id], f.path)
            except PathError:
                issues.append({"code": "bad_path", "fact": k, "msg": f"{f.call_id} has no {f.path}"})
                continue
            if not _same(v, f.value):
                issues.append({"code": "value_mismatch", "fact": k, "msg": f"{k}={f.value} but {f.call_id}:{f.path}={v}"})
        else:
            missing = [d for d in f.derived_from if d not in answer.facts]
            if missing or not f.derived_from:
                issues.append({"code": "bad_derivation", "fact": k, "msg": f"{k} derives from missing {missing or 'nothing'}"})
    vals = _numbers(answer.facts)
    text = re.sub(r"\b[A-Z]\d{3,}\b|\bP\d{2}\b", " ", answer.narrative)          # ids like C00010, P21
    for tok in _NUM.findall(text):
        try:
            x = abs(float(tok.replace(",", "")))
        except ValueError:
            continue
        if x in ALLOWED_CONSTANTS:
            continue
        if not _matches(tok, vals):
            issues.append({"code": "unsupported_number", "msg": f"narrative says {tok}, which no fact supports"})
    return issues
