import polars as pl
import pytest
from fixtures import make_root
from synth import make_model_frame

from rcs import features, models, phase2a


def test_test_weeks_load_only_when_unlocked(tmp_path):
    root = make_root(tmp_path)
    assert features.load_base(root, 91)["WEEK_NUM"].max() == 69
    assert features.load_base(root, 91, unlock_test=True)["WEEK_NUM"].max() == 70


def test_refit_keeps_the_test_window_out_of_validation():
    table, demo = make_model_frame(weeks=76)
    config = phase2a.study(table.filter(pl.col("WEEK_NUM") <= 55), demo, max_rounds=40)[1]
    _, validation, _ = models.refit_frozen(table, config)
    assert validation["WEEK_NUM"].min() == 56 and validation["WEEK_NUM"].max() == 69
