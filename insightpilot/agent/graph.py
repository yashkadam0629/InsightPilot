"""The analyst as a LangGraph state machine.

    route -> (clarify | plan) -> act -> compose -> verify -> (end | recompose once | fallback)

`compose` writes the brief with the deterministic composer, or with an LLM when one is
configured (it then only rewrites the narrative around the same cited facts). `verify`
re-checks every fact against the tool outputs and every number in the narrative; an LLM
narrative that fails is replaced by the template narrative, never shown.
"""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .analyst import PLANS, compose
from .router import Router
from .tools import Toolbox
from .verify import verify

MIN_CONFIDENCE = 0.2


class State(TypedDict, total=False):
    question: str
    params: dict
    intent: str
    confidence: float
    plan: list
    calls: list
    answer: Any
    issues: list
    narrator: str
    attempts: int
    trace: list


class Analyst:
    def __init__(self, toolbox: Toolbox, router: Router | None = None, narrator=None):
        self.tb, self.router, self.narrator = toolbox, router or Router(), narrator
        g = StateGraph(State)
        for name in ("route", "clarify", "plan", "act", "compose", "verify", "fallback"):
            g.add_node(name, getattr(self, "_" + name))
        g.set_entry_point("route")
        g.add_conditional_edges("route", lambda s: "plan" if s["confidence"] >= MIN_CONFIDENCE and s["intent"] != "out_of_scope" else "clarify")
        g.add_edge("clarify", END)
        g.add_edge("plan", "act")
        g.add_edge("act", "compose")
        g.add_edge("compose", "verify")
        g.add_conditional_edges("verify", self._after_verify)
        g.add_edge("fallback", END)
        self.graph = g.compile()

    def ask(self, question: str, **params) -> State:
        return self.graph.invoke({"question": question, "params": params, "attempts": 0, "trace": []})

    # ------------------------------------------------------------- nodes
    def _route(self, s: State):
        intent, conf = self.router.route(s["question"])
        return {"intent": intent, "confidence": conf, "trace": s["trace"] + [{"node": "route", "intent": intent, "confidence": round(conf, 3)}]}

    def _clarify(self, s: State):
        return {"answer": None, "trace": s["trace"] + [{"node": "clarify", "msg": "not sure what is being asked; listing what I can answer"}]}

    def _plan(self, s: State):
        plan = []
        for tool, args in PLANS[s["intent"]]:
            a = dict(args)
            for k, v in (s.get("params") or {}).items():
                if k in a:
                    a[k] = v
            if s["intent"] == "recommend" and not a.get("customer_id"):
                a["customer_id"] = self.tb.ws.ids.iloc[0]
            plan.append((tool, a))
        return {"plan": plan, "trace": s["trace"] + [{"node": "plan", "tools": [p[0] for p in plan]}]}

    def _act(self, s: State):
        calls = []
        for tool, args in s["plan"]:
            cid, res = self.tb.call(tool, **args)
            calls.append((cid, tool, res))
        return {"calls": calls, "trace": s["trace"] + [{"node": "act", "calls": [(c, t) for c, t, _ in calls]}]}

    def _compose(self, s: State):
        ans = compose(s["intent"], s["calls"])
        narrator = "template"
        if self.narrator is not None and s["attempts"] == 0:
            try:
                ans.narrative = self.narrator(s["question"], ans)
                narrator = "llm"
            except Exception as e:                       # network / quota: keep the template brief
                s["trace"].append({"node": "compose", "llm_error": str(e)[:200]})
        return {"answer": ans, "narrator": narrator, "attempts": s["attempts"] + 1,
                "trace": s["trace"] + [{"node": "compose", "narrator": narrator, "facts": len(ans.facts)}]}

    def _verify(self, s: State):
        issues = verify(s["answer"], {c: r for c, _, r in s["calls"]})
        return {"issues": issues, "trace": s["trace"] + [{"node": "verify", "issues": [i["code"] for i in issues]}]}

    def _after_verify(self, s: State):
        if not s["issues"]:
            return END
        return "compose" if s["narrator"] == "llm" and s["attempts"] < 2 else "fallback"

    def _fallback(self, s: State):
        ans = s["answer"]
        ans.narrative = "[withheld: the brief failed verification] " + "; ".join(f"{f.label}: {f.value}" for f in list(ans.facts.values())[:6]
                                                                                if not isinstance(f.value, (list, dict)))
        return {"answer": ans, "trace": s["trace"] + [{"node": "fallback"}]}
