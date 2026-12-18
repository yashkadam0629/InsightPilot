"""FastAPI service: ask the analyst, inspect the evidence, see the benchmark.

    uvicorn insightpilot.api.app:app --reload   ->   http://localhost:8000
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..agent.graph import Analyst
from ..agent.llm import make_narrator
from ..agent.router import Router
from ..agent.tools import Toolbox, Workspace
from ..sim.world import build_world

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title="InsightPilot", version="1.0")
_ws: dict[int, Workspace] = {}
_lock = threading.Lock()
_router = Router()
_narrator = make_narrator()


class AskIn(BaseModel):
    question: str
    seed: int = 0
    customer_id: str | None = None


def workspace(seed: int) -> Workspace:
    with _lock:
        if seed not in _ws:
            _ws[seed] = Workspace(build_world(seed))
        return _ws[seed]


@app.post("/api/ask")
def ask(q: AskIn):
    if not q.question.strip():
        raise HTTPException(400, "empty question")
    tb = Toolbox(workspace(q.seed))
    params = {"customer_id": q.customer_id} if q.customer_id else {}
    s = Analyst(tb, _router, _narrator).ask(q.question, **params)
    a = s.get("answer")
    out = {"question": q.question, "intent": s["intent"], "confidence": round(s["confidence"], 3), "trace": s["trace"],
           "issues": s.get("issues", []), "narrator": s.get("narrator")}
    if a is None:
        out["answer"] = None
        out["can_answer"] = ["churn drivers", "attribution", "media ROI", "budget reallocation", "sales forecast",
                             "customer lifetime value", "voice of customer", "segments", "lookalike audiences", "product recommendations"]
        return out
    out["answer"] = {"narrative": a.narrative, "actions": a.actions, "caveats": a.caveats,
                     "facts": [{"key": f.key, "label": f.label, "value": f.value if not isinstance(f.value, list) or len(f.value) < 20 else f"[{len(f.value)} items]",
                                "call_id": f.call_id, "path": f.path, "derived_from": f.derived_from} for f in a.facts.values()]}
    out["calls"] = [{"call_id": c.call_id, "tool": c.tool, "args": c.args, "ms": c.ms,
                     "result": c.result if len(json.dumps(c.result, default=str)) < 20000 else "(large result truncated)"} for c in tb.calls]
    return out


@app.get("/api/tools")
def tools():
    return Toolbox(None).schemas()


@app.get("/api/benchmark")
def benchmark():
    f = ROOT / "results" / "benchmark.json"
    if not f.exists():
        raise HTTPException(404, "run scripts/run_benchmark.py first")
    return json.loads(f.read_text())


app.mount("/figures", StaticFiles(directory=str(ROOT / "results" / "figures"), check_dir=False), name="figures")
app.mount("/static", StaticFiles(directory=str(ROOT / "web")), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
