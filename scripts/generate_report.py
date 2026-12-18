"""results/benchmark.json -> results/report.md + results/figures/*.png"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "benchmark.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
AG, NV, OR, TR = "#3e5bd8", "#a3a9b4", "#12b5a6", "#15181d"


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0d5dd")
    ax.tick_params(colors="#475467", labelsize=8.5)
    (ax.yaxis if grid == "y" else ax.xaxis).grid(True, color="#eef0f3")
    ax.set_axisbelow(True)


A, N = R["answers"]["agent"], R["answers"]["naive"]
LABEL = {"churn_drivers": "Churn drivers (delivery, support; not price)", "attr_most_valuable": "Most valuable channel",
         "attr_overcredited": "Channel last-click over-credits", "attr_undercredited": "Channel last-click under-credits",
         "mmm_best_strict": "Best-ROI media channel (exact)", "mmm_best_within_15pct": "Best-ROI channel (within 15% of best)",
         "mmm_worst": "Worst-ROI media channel", "forecast_mape_under_5pct": "13-week forecast error < 5%",
         "clv_orders_within_10pct": "6-month orders within 10%", "voc_negative_share_within_2pp": "Negative review share within 2 pts",
         "voc_top_complaint": "Top complaint topic", "voc_worst_delivery_region": "Region with worst delivery"}
keys = [k for k in LABEL if k in A]

fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
y = range(len(keys))
h = 0.38
ax.barh([i - h / 2 for i in y], [A[k] for k in keys], h * 0.9, color=AG, label="InsightPilot agent")
ax.barh([i + h / 2 for i in y], [N.get(k, 0) for k in keys], h * 0.9, color=NV, label="Dashboard analyst")
for i, k in zip(y, keys):
    ax.text(A[k] + 0.01, i - h / 2, f"{A[k]:.0%}", va="center", fontsize=7, color="#344054")
    ax.text(N.get(k, 0) + 0.01, i + h / 2, f"{N.get(k, 0):.0%}", va="center", fontsize=7, color="#98a2b3")
ax.set_yticks(list(y), [LABEL[k] for k in keys])
ax.invert_yaxis()
ax.set_xlim(0, 1.12)
ax.set_title(f"Right answer, share of {R['config']['seeds']} simulated companies", fontsize=10, loc="left")
style(ax, "x")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.06))
fig.tight_layout()
fig.savefig(FIG / "answers_agent_vs_naive.png")
plt.close(fig)

S = R["models"]["attribution_search_share"]
meth = ["last_touch", "linear", "markov", "shapley", "first_touch", "lift_tests"]
nice = {"last_touch": "Last touch", "linear": "Linear", "markov": "Markov", "shapley": "Shapley", "first_touch": "First touch", "lift_tests": "Lift tests"}
fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=150)
ax.bar(range(len(meth)), [S[m] for m in meth], 0.6, color=[NV, NV, NV, NV, NV, AG])
ax.axhline(S["truth"], color=TR, lw=1.2, ls="--")
ax.text(len(meth) - 0.5, S["truth"] + 0.015, f"true incremental share {S['truth']:.0%}", ha="right", fontsize=8)
for i, m in enumerate(meth):
    ax.text(i, S[m] + 0.01, f"{S[m]:.0%}", ha="center", fontsize=8, color="#344054")
ax.set_xticks(range(len(meth)), [nice[m] for m in meth])
ax.set_ylabel("Search's share of credit", fontsize=8.5)
ax.set_title("Search gets credit for demand it didn't create", fontsize=10, loc="left")
style(ax)
fig.tight_layout()
fig.savefig(FIG / "attribution_search_share.png")
plt.close(fig)

df = pd.DataFrame(R["per_seed"])
ag, nv = df[df.who == "agent"].set_index("seed"), df[df.who == "naive"].set_index("seed")
fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=150)
xs = list(ag.index)
ax.plot(xs, ag.budget_oracle_lift_pct, "o-", color=OR, ms=4, lw=1.5, label="Best possible (true curves)")
ax.plot(xs, ag.budget_true_lift_pct, "o-", color=AG, ms=4, lw=1.5, label="Agent's plan (calibrated MMM)")
ax.plot(xs, nv.budget_true_lift_pct, "o-", color=NV, ms=4, lw=1.5, label="Dashboard plan (OLS ROI)")
ax.axhline(0, color="#98a2b3", lw=0.8)
ax.set_xlabel("simulated company (seed)", fontsize=8.5)
ax.set_ylabel("true change in media sales, %", fontsize=8.5)
ax.set_title("Same budget, reallocated: what actually happens", fontsize=10, loc="left")
style(ax)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
fig.tight_layout()
fig.savefig(FIG / "budget_true_lift.png")
plt.close(fig)

M = R["models"]
panels = [("6-month orders: error vs actual (%)", ["BG/NBD", "Historical\nrate"], [M["clv_total_orders_error_pct"]["bgnbd"], M["clv_total_orders_error_pct"]["naive"]], "{:+.1f}%"),
          ("Review sentiment accuracy", ["Model", "Keywords"], [M["voc_sentiment_accuracy"]["model"], M["voc_sentiment_accuracy"]["lexicon"]], "{:.1%}"),
          ("Media ROI: mean abs. error", ["Calibrated\nMMM", "Plain\nMMM", "OLS"], [M["mmm_roi_mean_abs_pct_error"]["mmm_calibrated"], M["mmm_roi_mean_abs_pct_error"]["mmm"], M["mmm_roi_mean_abs_pct_error"]["naive_ols"]], "{:.0%}"),
          ("Sarcastic reviews: accuracy", ["Model", "Keywords"], [M["voc_sarcasm_accuracy"]["model"], M["voc_sarcasm_accuracy"]["lexicon"]], "{:.0%}")]
fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), dpi=150)
for ax, (t, labels, vals, f) in zip(axes, panels):
    ax.bar(range(len(vals)), vals, 0.6, color=[AG] + [NV] * (len(vals) - 1))
    for i, v in enumerate(vals):
        ax.text(i, v, f.format(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(vals)), labels, fontsize=7.5)
    ax.set_title(t, fontsize=8.5, loc="left")
    style(ax)
fig.tight_layout()
fig.savefig(FIG / "model_quality.png")
plt.close(fig)

# ------------------------------------------------------------------ markdown
f = lambda v: "-" if v is None else (f"{v:.0%}" if isinstance(v, float) and v <= 1.0001 else f"{v:.2f}")
md = [f"# InsightPilot benchmark\n\n{R['config']['seeds']} simulated companies (each: 6,000 customers, 40,000 journeys, 156 weeks of media, "
      f"20,000 prospects). Runtime {R['config']['seconds']} s.\n",
      "## Answers checked against ground truth\n", "| Question | Agent | Dashboard analyst |", "|---|---|---|"]
md += [f"| {LABEL[k]} | {A[k]:.0%} | {N.get(k, 0):.0%} |" for k in keys]
md += [f"| **All checks** | **{A['checks_passed']:.0%}** | **{N['checks_passed']:.0%}** |",
       f"\nBudget reallocation, true media-sales change: agent {A['budget_true_lift_pct']:+.1f}%, dashboard {N['budget_true_lift_pct']:+.1f}%, best possible {A['budget_oracle_lift_pct']:+.1f}%.",
       f"Lookalike audience precision (true top-decile prospects): agent {A['lookalike_precision']:.0%}, demographic rule {N['lookalike_precision']:.0%}, random 10%.",
       f"Media ROI rank correlation with truth (Spearman): agent {A.get('mmm_roi_rank_corr', float('nan')):.2f}, OLS {N.get('mmm_roi_rank_corr', float('nan')):.2f}.\n",
       "## Models\n", "| Model | Ours | Baseline |", "|---|---|---|",
       f"| CLV: total 6-month orders error | {M['clv_total_orders_error_pct']['bgnbd']:+.1f}% (BG/NBD) | {M['clv_total_orders_error_pct']['naive']:+.1f}% (historical rate) |",
       f"| CLV: per-customer MAE (orders) | {M['clv_mae_orders']['bgnbd']:.2f} | {M['clv_mae_orders']['naive']:.2f} |",
       f"| CLV: top-10% revenue captured | {M['clv_top10_capture']['bgnbd']:.1%} | {M['clv_top10_capture']['naive']:.1%} |",
       f"| Review sentiment accuracy | {M['voc_sentiment_accuracy']['model']:.1%} | {M['voc_sentiment_accuracy']['lexicon']:.1%} (keywords) |",
       f"| Review topic accuracy | {M['voc_topic_accuracy']['model']:.1%} | {M['voc_topic_accuracy']['lexicon']:.1%} |",
       f"| Sarcastic reviews, sentiment | {M['voc_sarcasm_accuracy']['model']:.0%} | {M['voc_sarcasm_accuracy']['lexicon']:.0%} |",
       f"| Churn AUC | {M['churn_auc']['gradient_boosting']:.3f} (GBM) | {M['churn_auc']['recency_only']:.3f} (recency) / {M['churn_auc']['bgnbd_expected_orders_only']:.3f} (BG/NBD) |",
       f"| Churn drivers recovered (delivery+support, not price) | {M['churn_drivers_recovered']:.0%} of companies | - |",
       f"| Attribution total abs. error | {M['attribution_total_abs_error']['lift_tests']:.2f} (lift tests) | last-touch {M['attribution_total_abs_error']['last_touch']:.2f}, Shapley {M['attribution_total_abs_error']['shapley']:.2f}, Markov {M['attribution_total_abs_error']['markov']:.2f} |",
       f"| Media ROI mean abs. error | {M['mmm_roi_mean_abs_pct_error']['mmm_calibrated']:.0%} (calibrated MMM) | {M['mmm_roi_mean_abs_pct_error']['mmm']:.0%} (plain MMM), {M['mmm_roi_mean_abs_pct_error']['naive_ols']:.0%} (OLS) |",
       f"| Recommendations hit@5 | {M['recs_hit_rate@5']['item_cf']:.1%} (item CF) | {M['recs_hit_rate@5']['popularity']:.1%} (popular) |",
       "\n## Agent plumbing\n",
       f"- Router on held-out phrasings: {R['router']['accuracy']:.0%} of {R['router']['questions']} (errors listed in benchmark.json).",
       f"- Verifier: caught {R['verifier_stress']['caught']} of {R['verifier_stress']['lying_briefs']} briefs with one planted false number; "
       f"honest briefs flagged: {R['verifier_stress']['honest_briefs_flagged']}.",
       f"- Grounding issues in the agent's own answers across all runs: {int(df[df.who == 'agent'].grounding_issues.sum())}.\n",
       "![answers](figures/answers_agent_vs_naive.png)\n", "![attribution](figures/attribution_search_share.png)\n",
       "![budget](figures/budget_true_lift.png)\n", "![models](figures/model_quality.png)\n"]
(ROOT / "results" / "report.md").write_text("\n".join(md))
print("wrote report.md and figures")
