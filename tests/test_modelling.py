import numpy as np
import polars as pl
import pytest
from synth import make_model_frame

from rcs import metrics, screens, woe


def test_ks_and_gini_match_hand_values():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    out = metrics.scores(y, p)
    assert out["auc"] == 0.75 and out["gini"] == 0.5 and out["ks"] == 0.5


def test_stability_matches_a_hand_computation():
    gini = [0.6, 0.5, 0.4]  # slope -0.1, zero residuals
    weekly = [{"week": w, "gini": g} for w, g in enumerate(gini)]
    assert metrics.stability(weekly) == pytest.approx(0.5 + 88 * -0.1)
    flat = [{"week": w, "gini": g} for w, g in enumerate([0.4, 0.6, 0.4])]
    resid = np.array([-1, 2, -1]) / 15
    assert metrics.stability(flat) == pytest.approx(np.mean([0.4, 0.6, 0.4]) - 0.5 * resid.std())


def test_single_class_weeks_are_skipped_and_listed():
    y = np.array([0, 1, 0, 0, 0, 1])
    out = metrics.evaluate(y, np.linspace(0, 1, 6), np.array([1, 1, 2, 2, 3, 3]))
    assert out["single_class_weeks"] == [2]
    assert [w["week"] for w in out["by_week"]] == [1, 2, 3]


def test_bootstrap_difference_is_seeded_and_brackets_a_clear_gap():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.2).astype(int)
    good, bad = y + rng.normal(size=2000), rng.normal(size=2000)
    first = metrics.bootstrap_gini_diff(y, good, bad, reps=100)
    assert first == metrics.bootstrap_gini_diff(y, good, bad, reps=100)
    assert first["low"] > 0


def test_woe_bins_are_monotonic_with_a_missing_bin():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(x - 1.5)))).astype(int)
    x[:400] = np.nan
    bins = woe.fit_bins(x, y)
    assert np.all(np.diff(bins["woe"]) < 0) or np.all(np.diff(bins["woe"]) > 0)
    assert min(bins["counts"]) >= 200 and bins["missing_count"] == 400
    assert woe.apply_bins(bins, np.array([np.nan]))[0] == bins["missing_woe"]
    assert bins["iv"] > 0.1


def test_woe_unseen_and_rare_levels_share_the_other_bin():
    x = np.array(["a"] * 500 + ["b"] * 480 + ["rare"] * 20, dtype=object)
    y = np.array([0, 1] * 500)
    bins = woe.fit_bins(x, y)
    seen = woe.apply_bins(bins, np.array(["rare", "never", "a"], dtype=object))
    assert seen[0] == seen[1] == bins["other_woe"]
    assert "rare" not in bins["levels"]


def test_small_missing_bin_is_neutral_and_its_count_hidden():
    x = np.concatenate([np.arange(1000.0), [np.nan] * 3])
    bins = woe.fit_bins(x, np.arange(1003) % 2)
    assert bins["missing_woe"] == 0 and bins["missing_count"] is None


def test_screens_remove_the_right_columns():
    table, demo = make_model_frame()
    features = [c for c in table.columns if c not in ("case_id", "WEEK_NUM", "target")]
    train = table.filter(pl.col("WEEK_NUM") <= 55)
    assert screens.too_empty_or_constant(train, features) == ["almost_empty", "constant"]
    assert "switched" in screens.unstable(train, features)
    assert "noise" not in screens.unstable(train, features)
    proxies = screens.proxy_audit(train, ["strong", "gender_proxy", "age_proxy_text", "noise"], demo)
    assert sorted(proxies) == ["age_proxy_text", "gender_proxy"]


def test_rare_category_levels_are_pooled():
    train = pl.DataFrame({"c": ["a"] * 995 + ["b"] * 5})
    levels = screens.fit_levels(train, ["c"])
    assert levels == {"c": ["a"]}
    assert screens.pool(pl.DataFrame({"c": ["b", "zzz", None]}), levels)["c"].to_list() == ["other", "other", None]


def test_correlation_prune_keeps_the_higher_iv():
    x = np.random.default_rng(0).normal(size=(500, 1))
    values = np.hstack([x, x * 3, np.random.default_rng(1).normal(size=(500, 1))])
    assert screens.prune_correlated(values, ["a", "b", "c"], {"a": 0.1, "b": 0.3, "c": 0.2}) == ["b", "c"]


@pytest.mark.parametrize("seed", range(3))
def test_woe_edges_match_bins_when_one_value_dominates(seed):
    rng = np.random.default_rng(seed)
    x = np.where(rng.random(4000) < 0.6, 0.0, rng.integers(1, 6, 4000).astype(float))
    y = (rng.random(4000) < 0.05 + 0.05 * x).astype(int)  # the minimum is also a quantile edge
    bins = woe.fit_bins(x, y)
    assert len(bins["woe"]) == len(bins["edges"]) + 1 == len(bins["counts"])
    assert sum(bins["counts"]) == 4000
    np.testing.assert_array_equal(np.unique(woe.apply_bins(bins, x), return_counts=True)[1].sum(), 4000)
