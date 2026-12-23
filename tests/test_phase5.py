import numpy as np
import pytest

from rcs import phase5


def test_wilson_interval_matches_a_hand_value():
    low, high = phase5.wilson(50, 100)
    assert (low, high) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))


def test_group_figures_and_the_unknown_group():
    y = np.r_[np.zeros(80), np.ones(20), np.zeros(90), np.ones(30)].astype(int)
    p = np.r_[np.full(60, 0.05), np.full(40, 0.5), np.full(90, 0.05), np.full(30, 0.5)]
    group = np.r_[np.full(100, "a"), np.full(120, "unknown")]
    out = phase5.audit(y, p, {"g": group}, cutoff=0.128, reps=50)
    a = out["g"]["a"]
    assert (a["cases"], a["defaults"]) == (100, 20)
    assert a["approval_rate"]["value"] == 0.6
    assert a["approval_non_defaulters"]["value"] == 0.75  # 60 of the 80
    assert a["observed_default_rate"]["value"] == 0.2
    assert a["predicted_pd"] == pytest.approx(0.23)
    assert a["predicted_over_observed"]["value"] == pytest.approx(1.15)
    assert a["small"] is True
    assert out["g"]["unknown"]["cases"] == 120
    assert out["all"]["cases"] == 220
    assert out["reference"]["g"] == "a" and "gap_vs_reference" not in a  # the largest known group
    gap = out["g"]["unknown"]["gap_vs_reference"]["approval_rate"]
    assert gap["value"] == pytest.approx(0.75 - 0.6) and gap["low"] < gap["value"] < gap["high"]


def test_small_cells_are_hidden():
    y = np.r_[np.zeros(95), np.ones(5), np.zeros(500), np.ones(100)].astype(int)
    p = np.r_[np.full(100, 0.01), np.full(400, 0.01), np.full(200, 0.5)]
    group = np.r_[np.full(100, "few"), np.full(600, "many")]
    few = phase5.audit(y, p, {"g": group}, cutoff=0.128, reps=20)["g"]["few"]
    assert few["defaults"] is None and few["observed_default_rate"] is None and few["auc"] is None
    assert few["approval_rate"] is None and few["approval_non_defaulters"] is None  # nobody declined
    tiny = phase5.audit(y[:610], p[:610], {"g": np.r_[np.full(600, "x"), np.full(10, "y")]}, 0.128, reps=20)
    assert tiny["g"]["y"] == {"cases": None, "small": True}


def test_age_bands():
    ages = np.array([np.nan, 17, 18, 24.9, 25, 64.9, 65, 101])
    assert phase5.age_band(ages).tolist() == [
        "unknown", "unknown", "under 25", "under 25", "25-34", "55-64", "65 and over", "unknown"]
