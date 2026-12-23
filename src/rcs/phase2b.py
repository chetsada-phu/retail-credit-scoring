"""Score the frozen models on validation (weeks 56-69) once. No tuning happens here."""
import json

import polars as pl

from rcs.features import LAST_TRAIN_WEEK, build
from rcs.metrics import bootstrap_gini_diff, evaluate, scores
from rcs.models import predict_lgbm, predict_scorecard, train_lgbm
from rcs.screens import pool


def score(table, config, reps=500):
    lgbm = config["lgbm"]
    levels = {**config["levels"], **lgbm["levels"]}
    table = pool(table.select("case_id", "WEEK_NUM", "target",
                              *dict.fromkeys(config["scorecard"]["features"] + lgbm["features"])), levels)
    train = table.filter(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK)
    validation = table.filter(pl.col("WEEK_NUM") > LAST_TRAIN_WEEK)
    booster = train_lgbm(train, lgbm["features"], lgbm["levels"], lgbm["params"], lgbm["rounds"])
    predict = {"scorecard": lambda f: predict_scorecard(config["scorecard"], f),
               "lgbm": lambda f: predict_lgbm(booster, f, lgbm["features"], lgbm["levels"])}
    for name, model in predict.items():
        gini = scores(train["target"].to_numpy(), model(train))["gini"]
        if abs(gini - config["train_gini"][name]) > 1e-4:
            raise ValueError(f"{name} did not reproduce: train Gini {gini} vs {config['train_gini'][name]}")
    p = {name: model(validation) for name, model in predict.items()}
    y, week = validation["target"].to_numpy(), validation["WEEK_NUM"].to_numpy()
    interval = bootstrap_gini_diff(y, p["lgbm"], p["scorecard"], reps=reps)
    step1 = config["oof_stability"]["lgbm"] > config["oof_stability"]["scorecard"]
    step2 = interval["low"] > 0
    return {"validation": {name: evaluate(y, pred, week) for name, pred in p.items()},
            "gini_difference": interval,
            "choice": {"step1_oof_stability": step1, "step2_validation_interval": step2,
                       "primary": "lgbm" if step1 and step2 else "scorecard"}}


def run(root, out_path, min_cell=20):
    table, _ = build(root, rules=True)
    report = score(table, CONFIG)  # CONFIG is written into the script by kernels/build.py
    with open(out_path, "w") as f:
        json.dump(report, f)
    print(report["choice"])
