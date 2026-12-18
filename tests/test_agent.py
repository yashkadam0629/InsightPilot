import json

import httpx
import pytest

from insightpilot.agent.analyst import Fact
from insightpilot.agent.graph import Analyst
from insightpilot.agent.llm import make_narrator
from insightpilot.agent.verify import verify
from insightpilot.eval.benchmark import router_eval
from insightpilot.agent.router import Router


@pytest.fixture(scope="module")
def analyst(ws):
    from insightpilot.agent.tools import Toolbox
    return Analyst(Toolbox(ws))


def test_tools_log_calls_with_ids(tb):
    cid, res = tb.call("lift_test", channel="Display")
    assert cid == "call_1" and tb.get("call_1").result == res
    with pytest.raises(KeyError):
        tb.call("drop_tables")
    with pytest.raises(ValueError):
        tb.call("lift_test", channel="Radio")


def test_tool_results_are_json(tb):
    for name in ("segments", "attribution", "budget_plan"):
        json.dumps(tb.call(name)[1])


def test_router_held_out_accuracy():
    assert router_eval(Router())["accuracy"] >= 0.85


@pytest.mark.parametrize("q,intent", [("Why are customers leaving us?", "churn"), ("Is last click over-crediting search?", "attribution"),
                                      ("What are people complaining about?", "voc"), ("Forecast next quarter sales", "forecast")])
def test_end_to_end_answers_are_verified(analyst, q, intent):
    s = analyst.ask(q)
    assert s["intent"] == intent
    assert s["issues"] == []
    assert s["answer"].narrative and s["answer"].facts
    nodes = [t["node"] for t in s["trace"]]
    assert nodes[:5] == ["route", "plan", "act", "compose", "verify"]


def test_off_topic_goes_to_clarify(analyst):
    s = analyst.ask("what's the weather in Mumbai tomorrow?")
    assert s["answer"] is None and s["trace"][-1]["node"] == "clarify"


def test_churn_answer_names_planted_drivers(analyst):
    a = analyst.ask("What is driving churn?")["answer"]
    assert set(a.value("drivers")) == {"delivery", "support"}


def test_verifier_catches_fabrication(analyst):
    s = analyst.ask("Which media channel has the best ROI?")
    a, calls = s["answer"], {c: r for c, _, r in s["calls"]}
    a.narrative += " TV returned 9.73 per rupee last year."
    assert any(i["code"] == "unsupported_number" for i in verify(a, calls))
    k = next(iter(a.facts))
    a.facts[k] = Fact(k, 123456.0, "x", a.facts[k].call_id, a.facts[k].path)
    assert any(i["code"] == "value_mismatch" for i in verify(a, calls))
    a.facts["ghost"] = Fact("ghost", 1, "x", "call_999", "a")
    assert any(i["code"] == "unknown_call" for i in verify(a, calls))


def _llm_client(text):
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"content": [{"type": "text", "text": text}]})))


def test_llm_narrator_honest_brief_passes(ws):
    from insightpilot.agent.tools import Toolbox
    tb = Toolbox(ws)
    base = Analyst(tb).ask("What are people complaining about in reviews?")["answer"]
    honest = Analyst(Toolbox(ws), narrator=make_narrator("anthropic", "m", http=_llm_client(base.narrative))).ask("What are people complaining about in reviews?")
    assert honest["narrator"] == "llm" and honest["issues"] == []


def test_llm_narrator_lie_is_replaced(ws):
    from insightpilot.agent.tools import Toolbox
    lying = make_narrator("anthropic", "m", http=_llm_client("Reviews are 91.3% negative, mostly about the app."))
    s = Analyst(Toolbox(ws), narrator=lying).ask("What are people complaining about in reviews?")
    nodes = [t["node"] for t in s["trace"]]
    assert "91.3" not in s["answer"].narrative                 # the false brief never reaches the user
    assert nodes.count("compose") == 2 and s["narrator"] == "template" and s["issues"] == []
