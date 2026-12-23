"""Score the frozen models on the test window once. Rules: docs/plan.md, section 9."""
import json

import numpy as np
import polars as pl

from rcs.features import LAST_TRAIN_WEEK, TAX, build, load_base, shard_paths
from rcs.metrics import bootstrap_gini_diff, evaluate, scores
from rcs.models import matrix, predict_lgbm, predict_scorecard, refit_frozen
from rcs.phase3 import ASSUMPTIONS, apply_calibration, by_week, calibration_metrics, logistic, policy, reason_frequencies, reliability
from rcs.screens import as_array, pool, psi

TEST_WINDOW = (70, 91)  # the rehearsal build overrides this with the validation window
QUANTILES = {"p01": .01, "p10": .1, "p25": .25, "p50": .5, "p75": .75, "p90": .9, "p99": .99}


def versions():
    import lightgbm
    import sklearn
    return {"lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
            "polars": pl.__version__, "numpy": np.__version__}


def check(label, got, expected, tolerance):
    if abs(got - expected) > tolerance:
        raise ValueError(f"{label} did not reproduce: {got} vs {expected}")


def evaluate_frozen(table, cfg, window, min_cell=20, reps=500):
    """Everything is checked against the frozen values before a row of the window is scored."""
    if versions() != cfg["versions"]:
        raise ValueError(f"library versions differ: {versions()} vs {cfg['versions']}")
    if cfg["assumptions"] != ASSUMPTIONS:
        raise ValueError("assumptions differ from the frozen file")
    lgbm, card = cfg["lgbm"], cfg["scorecard"]
    train, validation, booster = refit_frozen(table, cfg)

    def raw_score(frame):
        return booster.predict(matrix(frame, lgbm["features"], lgbm["levels"]), raw_score=True)

    for name, p in [("scorecard", predict_scorecard(card, validation)),
                    ("lgbm", predict_lgbm(booster, validation, lgbm["features"], lgbm["levels"]))]:
        check(f"{name} validation Gini", scores(validation["target"].to_numpy(), p)["gini"],
              cfg["validation_gini"][name], 1e-4)
    raw_train, raw_validation = raw_score(train), raw_score(validation)
    for name, q in QUANTILES.items():
        check(f"train score {name}", float(np.quantile(raw_train, q)),
              cfg["frozen"]["train_raw_score_quantiles"][name], 1e-3)

    levels = {**cfg["levels"], **lgbm["levels"]}
    test = pool(table.select(train.columns).filter(pl.col("WEEK_NUM").is_between(*window)), levels)
    y, week = test["target"].to_numpy(), test["WEEK_NUM"].to_numpy()
    raw = raw_score(test)
    p = apply_calibration(cfg["frozen"]["calibration"], raw)
    card_p = predict_scorecard(card, test)
    cutoff = cfg["frozen"]["cutoff"]
    declined = p >= cutoff
    x = matrix(test, lgbm["features"], lgbm["levels"])
    contrib = (booster.predict(x[declined], pred_contrib=True)[:, :-1] if declined.any()
               else np.empty((0, len(lgbm["features"]))))
    return {
        "window": list(window),
        "primary": cfg["primary"],
        "models": {"lgbm": evaluate(y, p, week), "scorecard": evaluate(y, card_p, week)},
        "gini_difference": bootstrap_gini_diff(y, p, card_p, reps=reps),
        "calibration": {"calibrated": calibration_metrics(y, p), "uncalibrated": calibration_metrics(y, logistic(raw)),
                        "deciles": reliability(y, p), "by_week": by_week(y, p, week, cutoff, min_cell)},
        "policy": {"at_cutoff": policy(y, p, cutoff, ASSUMPTIONS),
                   "approve_everyone": policy(y, p, np.inf, ASSUMPTIONS)},
        "reasons": reason_frequencies(contrib, x[declined], lgbm["features"], min_cell),
        "psi": {
            "score_train_vs_test": {"lgbm": psi(raw_train, raw),
                                    "scorecard": psi(predict_scorecard(card, train), card_p)},
            "score_validation_vs_test": {"lgbm": psi(raw_validation, raw),
                                         "scorecard": psi(predict_scorecard(card, validation), card_p)},
            "features_train_vs_test": {f: psi(as_array(train, f), as_array(test, f)) for f in cfg["top_features"]},
        },
    }


def over_time(root, table, coverage, unlock, min_cell):
    """Default rate, missingness and source coverage by month, including the scored window."""
    features = [c for c in table.columns if c not in ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"]]
    base = load_base(root, TEST_WINDOW[1], unlock_test=unlock)
    for name, _ in TAX:
        ids = pl.concat([pl.scan_parquet(p).select("case_id") for p in shard_paths(root, name)]).collect()["case_id"]
        coverage = coverage.with_columns(pl.col("case_id").is_in(ids.unique().implode()).alias(name))
    months = (table.group_by("MONTH").agg(
        cases=pl.len(), default_rate=pl.col("target").mean(),
        missing=pl.mean_horizontal(pl.col(c).is_null().mean() for c in features))
        .filter(pl.col("cases") >= min_cell).sort("MONTH"))
    shares = (coverage.join(base.select("case_id", "MONTH"), on="case_id")
              .group_by("MONTH").agg(pl.exclude("case_id").mean()))
    return months.join(shares, on="MONTH", how="left", maintain_order="left").to_dicts()


def run(root, out_path, min_cell=20):
    unlock = TEST_WINDOW[1] > 69
    table, stats = build(root, rules=True, last_week=TEST_WINDOW[1], unlock_test=unlock)
    report = evaluate_frozen(table, CONFIG, TEST_WINDOW, min_cell)  # CONFIG comes from config/frozen.json
    report["by_month"] = over_time(root, table, stats["coverage"], unlock, min_cell)
    report["versions"] = versions()
    with open(out_path, "w") as f:
        json.dump(report, f)
    print("done", report["window"])
