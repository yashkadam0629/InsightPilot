const $ = (s) => document.querySelector(s);
const esc = (x) => String(x ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v) => typeof v === "number" ? (Math.abs(v) >= 1000 ? v.toLocaleString("en-IN", { maximumFractionDigits: 0 }) : String(+v.toFixed(4))) : (typeof v === "object" ? JSON.stringify(v) : String(v));
const EXAMPLES = ["Why are our customers leaving?", "Is last-click giving Search too much credit?", "Which media channel gives the best return?",
  "How should I split next quarter's media budget?", "Forecast sales for the next quarter", "How many orders will existing customers place in the next 6 months?",
  "What are people complaining about in reviews?", "Which customers need a win-back campaign?", "Find prospects that look like our best customers",
  "What should we recommend to customer C00042?"];

document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.id === b.dataset.tab));
  if (b.dataset.tab === "bench") loadBench();
}));

$("#chips").innerHTML = EXAMPLES.map((q) => `<button class="chip">${esc(q)}</button>`).join("");
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => { $("#q").value = c.textContent; ask(); }));
$("#f").addEventListener("submit", (e) => { e.preventDefault(); ask(); });

async function ask() {
  const question = $("#q").value.trim();
  if (!question) return;
  const m = question.match(/C\d{5}/);
  $("#status").textContent = "Thinking… (the first question fits all models, about 15 s)";
  $("#out").innerHTML = "";
  const r = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, customer_id: m ? m[0] : null }) });
  const d = await r.json();
  $("#status").textContent = "";
  render(d);
}

function render(d) {
  const trace = `<div class="trace">${d.trace.map((t, i) => `${i ? '<span class="arrow">→</span>' : ""}<span class="node">${esc(t.node)}${t.intent ? ": " + esc(t.intent) + " (" + t.confidence + ")" : ""}${t.tools ? ": " + esc(t.tools.join(", ")) : ""}${t.issues ? (t.issues.length ? ": " + esc(t.issues.join(", ")) : ": all facts verified") : ""}</span>`).join("")}</div>`;
  if (!d.answer) {
    $("#out").innerHTML = `<div class="card"><div class="brief">I can't answer that from the customer data. I can help with: ${esc(d.can_answer.join(", "))}.</div></div><div class="card"><h3>How it decided</h3>${trace}</div>`;
    return;
  }
  const a = d.answer;
  const verified = !d.issues.length;
  $("#out").innerHTML = `
  <div class="card"><span class="pill ${verified ? "ok" : "bad"}">${verified ? "✓ every number traced to a tool result" : "✗ " + d.issues.length + " verification issues"}</span><span class="pill">${esc(d.intent)}</span><span class="pill">narrator: ${esc(d.narrator)}</span>
    <p class="brief">${esc(a.narrative)}</p>
    ${a.actions.length ? `<h3>Recommended actions</h3><ul>${a.actions.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
    ${a.caveats.length ? `<p class="muted">${a.caveats.map(esc).join(" ")}</p>` : ""}</div>
  <div class="card"><h3>Evidence</h3><table><tr><th>Fact</th><th class="num">Value</th><th>Source</th></tr>
    ${a.facts.map((f) => `<tr><td>${esc(f.label)}</td><td class="num">${esc(fmt(f.value))}</td><td>${f.call_id ? `<span class="cite">${esc(f.call_id)} → ${esc(f.path)}</span>` : `<span class="muted">derived from ${esc(f.derived_from.join(", "))}</span>`}</td></tr>`).join("")}</table></div>
  <div class="card"><h3>How it got there</h3>${trace}
    ${d.calls.map((c) => `<details><summary><span class="cite">${esc(c.call_id)}</span> ${esc(c.tool)}(${esc(JSON.stringify(c.args))}) · ${c.ms} ms</summary><pre>${esc(JSON.stringify(c.result, null, 1))}</pre></details>`).join("")}</div>`;
}

async function loadBench() {
  const r = await fetch("/api/benchmark");
  if (!r.ok) { $("#bconf").textContent = "Run python scripts/run_benchmark.py first."; return; }
  const b = await r.json();
  const A = b.answers.agent, N = b.answers.naive;
  $("#bconf").textContent = `${b.config.seeds} simulated companies · agent passed ${(A.checks_passed * 100).toFixed(0)}% of ground-truth checks vs ${(N.checks_passed * 100).toFixed(0)}% for a dashboard analyst · router ${(b.router.accuracy * 100).toFixed(0)}% on held-out phrasings · verifier caught ${(b.verifier_stress.catch_rate * 100).toFixed(0)}% of planted false numbers.`;
  const keys = Object.keys(A).filter((k) => k !== "checks_passed");
  $("#btab").innerHTML = `<div class="card"><table><tr><th>Check</th><th class="num">Agent</th><th class="num">Dashboard analyst</th></tr>${keys.map((k) => `<tr><td>${esc(k.replaceAll("_", " "))}</td><td class="num">${fmt(A[k])}</td><td class="num">${fmt(N[k])}</td></tr>`).join("")}</table></div>`;
  $("#figs").innerHTML = ["answers_agent_vs_naive.png", "attribution_search_share.png", "budget_true_lift.png", "model_quality.png"].map((f) => `<img src="/figures/${f}" alt="${f}">`).join("");
}
