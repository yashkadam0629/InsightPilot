from fastapi.testclient import TestClient


def test_api_ask_and_clarify():
    from insightpilot.api.app import app
    c = TestClient(app)
    r = c.post("/api/ask", json={"question": "Which customers need a win-back campaign?", "seed": 3}).json()
    assert r["intent"] == "segments" and r["answer"]["facts"] and not r["issues"]
    assert all(f["call_id"] or f["derived_from"] for f in r["answer"]["facts"])
    r = c.post("/api/ask", json={"question": "tell me a joke", "seed": 3}).json()
    assert r["answer"] is None and r["can_answer"]
    assert c.post("/api/ask", json={"question": "  "}).status_code == 400
    assert c.get("/").status_code == 200 and c.get("/static/app.js").status_code == 200
    assert len(c.get("/api/tools").json()) == 11
