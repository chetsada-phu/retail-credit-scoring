import json

import numpy as np
import polars as pl
import pytest
from synth import make_model_frame

from rcs import models, phase2a, phase2b


@pytest.fixture(scope="module")
def studied():
    table, demo = make_model_frame()
    train = table.filter(pl.col("WEEK_NUM") <= 55)
    return table, demo, *phase2a.study(train, demo, max_rounds=60)


def test_each_rule_removes_what_it_should(studied):
    report = studied[2]
    removed = report["removed"]
    assert sorted(removed["proxy"]) == ["age_proxy_text", "gender_proxy"]
    assert removed["empty_or_constant"] == ["almost_empty", "constant"]
    assert removed["psi"] == ["switched"]
    assert list(removed["review"]) == ["leak"]


def test_models_use_the_signal_and_prune_the_copy(studied):
    report, config = studied[2], studied[3]
    for features in (config["scorecard"]["features"], config["lgbm"]["features"]):
        assert len({"strong", "copy_of_strong"} & set(features)) == 1
    assert all(c < 0 for c in config["scorecard"]["coef"])
    assert report["oof"]["scorecard"]["by_fold"][0]["gini"] > 0.2  # weekly stability is too noisy at this size
    assert report["oof"]["lgbm"]["by_week"][0]["week"] == 28
    assert "overall" not in report["oof"]["lgbm"]  # scales differ across folds
    json.dumps(report), json.dumps(config)


def test_validation_labels_change_nothing_fitted(studied):
    table, demo, _, config = studied
    flipped = table.with_columns(
        pl.when(pl.col("WEEK_NUM") > 55).then(1 - pl.col("target")).otherwise(pl.col("target")).alias("target"))
    again = phase2a.study(flipped.filter(pl.col("WEEK_NUM") <= 55), demo, max_rounds=60)[1]
    assert again == config


def test_study_refuses_weeks_beyond_train():
    table, demo = make_model_frame()
    with pytest.raises(ValueError, match="train weeks only"):
        phase2a.study(table, demo)


def test_frozen_models_are_scored_on_validation(studied):
    table, _, _, config = studied
    out = phase2b.score(table, config)
    assert out["validation"]["scorecard"]["overall"]["gini"] > 0.3
    assert set(out["choice"]) == {"step1_oof_stability", "step2_validation_interval", "primary"}
    broken = {**config, "train_gini": {"scorecard": 0.0, "lgbm": 0.0}}
    with pytest.raises(ValueError, match="reproduce"):
        phase2b.score(table, broken)


def test_lgbm_matrix_maps_unseen_levels_to_other():
    frame = pl.DataFrame({"c": ["a", "zzz", None]})
    x = models.matrix(frame, ["c"], {"c": ["a"]})
    assert x[0, 0] == 0 and x[1, 0] == 1 and np.isnan(x[2, 0])
