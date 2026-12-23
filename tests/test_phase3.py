import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synth import make_model_frame

from rcs import models, phase2a, phase3

A = phase3.ASSUMPTIONS


def test_breakeven_and_profit_match_hand_values():
    assert phase3.breakeven(A) == pytest.approx(0.10 / 0.78)
    y, p = np.array([0, 1, 0]), np.array([0.05, 0.10, 0.50])
    out = phase3.policy(y, p, phase3.breakeven(A), A)
    assert out["approval_rate"] == pytest.approx(2 / 3) and out["bad_rate"] == 0.5
    assert out["realised_per_1000"] == pytest.approx((0.10 - 0.68) / 3 * 1000)
    expected = (0.95 * 0.10 - 0.05 * 0.68) + (0.90 * 0.10 - 0.10 * 0.68)
    assert out["expected_per_1000"] == pytest.approx(expected / 3 * 1000)


def test_calibration_preserves_ranking_and_fixes_the_level():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(raw - 3)))).astype(int)
    cal = phase3.calibrate(raw, y)
    p = phase3.apply_calibration(cal, raw)
    assert np.all(np.diff(p[np.argsort(raw)]) >= 0)
    assert p.mean() == pytest.approx(y.mean(), abs=1e-3)
    metrics = phase3.calibration_metrics(y, p)
    assert metrics["slope"] == pytest.approx(1, abs=1e-3) and metrics["intercept"] == pytest.approx(0, abs=1e-2)


def test_every_frozen_feature_has_a_reason_group():
    config = json.loads((Path(__file__).parents[1] / "reports" / "phase2a.json").read_text())["config"]
    assert [f for f in config["lgbm"]["features"] if phase3.reason_group(f) is None] == []


def test_reasons_are_summed_by_group_and_small_counts_hidden():
    features = ["static_0__maxdpdlast24m_143P", "applprev_1__maxdpdtolerance_577P__max", "static_0__price_1097A"]
    contrib = np.array([[0.2, 0.3, 0.4]] * 30 + [[-1.0, 0.0, 0.1]] * 3)
    x = np.ones((33, 3))
    x[:30, 1] = np.nan  # the strongest late-payment value is missing
    out = phase3.reason_frequencies(contrib, x, features, min_cell=20)
    assert out["declined"] == 33
    assert out["principal"] == {"late_payments, information missing": 30}
    assert out["any_of_four"] == {"loan_terms": 33, "late_payments, information missing": 30}


def test_lightgbm_contributions_add_up_to_the_raw_score():
    table, demo = make_model_frame()
    config = phase2a.study(table.filter(pl.col("WEEK_NUM") <= 55), demo, max_rounds=40)[1]
    train, _, booster = models.refit_frozen(table, config)
    lgbm = config["lgbm"]
    x = models.matrix(train.head(50), lgbm["features"], lgbm["levels"])
    np.testing.assert_allclose(booster.predict(x, pred_contrib=True).sum(axis=1),
                               booster.predict(x, raw_score=True), rtol=1e-6)


def test_weekly_cells_under_the_minimum_are_suppressed():
    y, p = np.zeros(60), np.r_[np.full(50, 0.01), np.full(10, 0.9)]
    week = np.r_[np.full(30, 1), np.full(30, 2)]
    rows = phase3.by_week(y, p, week, 0.5, min_cell=20)
    assert rows[0]["approval_rate"] is None  # nobody declined in week 1
    assert rows[1]["approval_rate"] is None  # 10 declined
