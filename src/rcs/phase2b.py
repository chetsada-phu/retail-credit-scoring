"""Score the frozen models on validation (weeks 56-69) once. No tuning happens here."""
import json

from rcs.features import build
from rcs.metrics import bootstrap_gini_diff, evaluate
from rcs.models import predict_lgbm, predict_scorecard, refit_frozen


def score(table, config, reps=500):
    lgbm = config["lgbm"]
    _, validation, booster = refit_frozen(table, config)
    predict = {"scorecard": lambda f: predict_scorecard(config["scorecard"], f),
               "lgbm": lambda f: predict_lgbm(booster, f, lgbm["features"], lgbm["levels"])}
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
    smallest = min(w["cases"] for m in report["validation"].values() for w in m["by_week"])
    if smallest < min_cell:
        raise ValueError(f"a weekly cell has fewer than {min_cell} cases")
    with open(out_path, "w") as f:
        json.dump(report, f)
    print(report["choice"])
