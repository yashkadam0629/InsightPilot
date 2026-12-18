import numpy as np
import pandas as pd

from insightpilot.models import attribution as att
from insightpilot.models.clv import BGNBD, evaluate_clv
from insightpilot.models.mmm import MMM, optimise_budget, true_response_fn
from insightpilot.models.voc import lexicon_baseline
from insightpilot.sim.world import JOURNEY_CHANNELS, MEDIA_CHANNELS, adstock, build_world, hill, journey_lift_test


def test_world_deterministic():
    a, b = build_world(5, 300, 500, 200), build_world(5, 300, 500, 200)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    assert a.reviews.text.tolist() == b.reviews.text.tolist()


def test_truth_not_in_observed_tables(world):
    for df in (world.customers, world.transactions, world.journeys, world.media, world.prospects):
        assert not {"latent_value", "intent", "base_p"} & set(df.columns)


def test_adstock_and_hill():
    x = adstock(np.array([1.0, 0, 0]), 0.5)
    assert np.allclose(x, [1, 0.5, 0.25])
    assert hill(np.array([2.0]), 2.0)[0] == 0.5


def test_bgnbd_recovers_simulated_params():
    r = np.random.default_rng(0)
    n = 3000
    lam, p = r.gamma(0.8, 1 / 4.0, n), r.beta(1.0, 9.0, n)
    xs, txs, Ts = [], [], []
    for i in range(n):
        T = 52.0
        t, x, tx = 0.0, 0, 0.0
        while True:
            if r.random() < p[i]:
                break
            t += r.exponential(1 / lam[i])
            if t > T:
                break
            x, tx = x + 1, t
        xs.append(x), txs.append(tx), Ts.append(T)
    m = BGNBD().fit(np.array(xs), np.array(txs), np.array(Ts))
    assert abs(m.r - 0.8) < 0.25 and abs(m.alpha - 4.0) < 1.5
    assert abs(m.a / (m.a + m.b) - 0.1) < 0.04


def test_clv_beats_naive(ws, world):
    ids = world.customers.customer_id
    e = evaluate_clv(ws.clv[0], pd.Series(world.truth["holdout_tx"], index=ids), pd.Series(world.truth["holdout_rev"], index=ids))
    assert e["mae_orders"]["bgnbd"] < e["mae_orders"]["naive"]
    assert abs(e["total_orders"]["bgnbd"] / e["total_orders"]["actual"] - 1) < 0.1


def test_voc_beats_lexicon_and_handles_sarcasm(ws):
    m = ws.voc[1]
    assert m["sentiment_accuracy"]["model"] > m["sentiment_accuracy"]["lexicon"] + 0.08
    assert m["sarcasm_sentiment_accuracy"]["model"] > m["sarcasm_sentiment_accuracy"]["lexicon"]
    assert lexicon_baseline(["great, only 9 days late 🙄"]).sentiment[0] != "negative"     # what keywords get wrong


def test_churn_drivers_are_the_planted_ones(ws):
    _, pred, drv = ws.churn
    assert set(drv["drivers"]) == {"delivery", "support"}
    assert "price" in drv["not_drivers"]
    assert pred["auc"]["gradient_boosting"] > 0.75


def test_attribution_last_touch_overcredits_search_and_lift_tests_fix_it(world):
    truth = world.truth["attribution_true_share"]
    m = att.rule_based(world.journeys, JOURNEY_CHANNELS)
    m["lift"] = att.lift_shares({c: journey_lift_test(world, c) for c in JOURNEY_CHANNELS})
    cmp = att.compare_to_truth(m, truth)
    assert cmp["last_touch"]["most_over_credited"] == "Search"
    assert cmp["lift"]["total_abs_error"] < cmp["last_touch"]["total_abs_error"] / 3


def test_markov_and_shapley_are_distributions(world):
    for f in (att.markov, att.shapley):
        s = f(world.journeys, JOURNEY_CHANNELS)
        assert abs(sum(s.values()) - 1) < 1e-9 and min(s.values()) >= 0


def test_calibrated_mmm_beats_plain_and_budget_plan_helps(world, ws):
    true = world.truth["media_roi"]
    err = lambda roi: np.mean([abs(roi[c] / true[c] - 1) for c in MEDIA_CHANNELS])
    plain = MMM(MEDIA_CHANNELS).fit(world.media)
    assert err(ws.mmm[0].roi()) <= err(plain.roi()) + 0.05
    cur = {c: world.media[f"spend_{c}"].mean() for c in MEDIA_CHANNELS}
    tf = true_response_fn(world.truth["media_params"])
    plan = optimise_budget(ws.mmm[0].steady_response, MEDIA_CHANNELS, cur)
    assert abs(sum(plan.values()) - sum(cur.values())) / sum(cur.values()) < 0.02            # same budget
    assert sum(tf(c, plan[c]) for c in MEDIA_CHANNELS) > sum(tf(c, cur[c]) for c in MEDIA_CHANNELS)
    assert all(0.5 * cur[c] - 1 <= plan[c] <= 1.5 * cur[c] + 1 for c in MEDIA_CHANNELS)      # guardrail
