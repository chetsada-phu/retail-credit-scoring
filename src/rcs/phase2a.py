"""Screens, proxy audit, time-ordered folds and frozen model settings. Train weeks only."""
import json

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from rcs.features import BLANK_IF_LATE, LAST_TRAIN_WEEK, build, scan, shard_paths
from rcs.metrics import evaluate, scores
from rcs.models import GRID, IV_MAX, dataset, find_rounds, fit_all_bins, fit_scorecard, lgb_params
from rcs.models import predict_lgbm, predict_scorecard, train_lgbm, uncorrelated, matrix
from rcs.screens import as_array, fit_levels, pool, proxy_audit, too_empty_or_constant, unstable

NOT_PREDICTORS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"]
FOLDS = [(27, 28, 37), (37, 38, 46), (46, 47, 55)]  # fit up to, evaluate from, evaluate to
REVIEW_AUC = 0.80


def load_demo(root, base):
    """Age, gender and marital status, for the audit only. Never part of the model table."""
    def applicant(table, columns):
        lf = scan_all(table)
        names = lf.collect_schema().names()
        if "num_group1" in names:
            lf = lf.filter(pl.col("num_group1") == 0)
        return lf.select("case_id", "decision", *[c for c in columns if c in names]).collect()

    def scan_all(table):
        # scan() drops excluded columns, so read the shards directly here
        context = base.lazy().select("case_id", pl.col("date_decision").alias("decision"))
        return pl.concat([pl.scan_parquet(p) for p in shard_paths(root, table)]).join(context, on="case_id")

    person = applicant("person_1", ["birth_259D", "sex_738L", "familystate_447L"])
    bureau = applicant("static_cb_0", ["dateofbirth_337D"])
    married = person["familystate_447L"].drop_nulls().mode().sort()[0]
    born = pl.col("birth_259D").str.to_date("%Y-%m-%d", strict=False)
    if "dateofbirth_337D" in bureau.columns:
        born = born.fill_null(pl.col("dateofbirth_337D").str.to_date("%Y-%m-%d", strict=False))
        person = person.join(bureau.drop("decision"), on="case_id", how="left")
    return person.select(
        "case_id",
        age=(pl.col("decision") - born).dt.total_days() / 365.25,
        female=pl.when(pl.col("sex_738L").is_not_null()).then((pl.col("sex_738L") == "F").cast(pl.Float64)),
        married=pl.when(pl.col("familystate_447L").is_not_null())
        .then((pl.col("familystate_447L") == married).cast(pl.Float64)))


def review_list(frame, features, bins):
    """Too good to be true: AUC above 0.80 either way, or IV above 0.5. Left out until reviewed."""
    y = frame["target"].to_numpy()
    out = {}
    for name in features:
        auc = None
        if frame.schema[name] != pl.String:
            x = as_array(frame, name)
            present = ~np.isnan(x)
            if 0 < y[present].sum() < present.sum():
                auc = float(roc_auc_score(y[present], x[present]))
        if bins[name]["iv"] > IV_MAX or (auc is not None and max(auc, 1 - auc) > REVIEW_AUC):
            out[name] = {"iv": bins[name]["iv"], "auc": auc}
    return out


def predictability(train, features, levels, demo):
    """How well the chosen features give away gender and age band (weeks 42-55)."""
    joined = train.join(demo, on="case_id", how="left", maintain_order="left")
    median_age = joined["age"].median()
    targets = {"female": joined["female"], "older_than_median": (joined["age"] > median_age).cast(pl.Float64)}
    out = {}
    for label, values in targets.items():
        frame = joined.with_columns(values.cast(pl.Int8).alias("target")).filter(pl.col("target").is_not_null())
        fit, check = frame.filter(pl.col("WEEK_NUM") <= 41), frame.filter(pl.col("WEEK_NUM") > 41)
        booster = train_lgbm(fit, features, levels, lgb_params(fit.height, {"num_leaves": 31}), 200)
        out[label] = scores(check["target"].to_numpy(), predict_lgbm(booster, check, features, levels))["auc"]
    return out


def out_of_fold(train, features, levels, max_rounds, fixed=None):
    """Fold predictions. fixed = (params per fold) reruns LightGBM without searching again."""
    folds = []
    for i, (fit_to, first, last) in enumerate(FOLDS):
        fit = train.filter(pl.col("WEEK_NUM") <= fit_to)
        check = train.filter((pl.col("WEEK_NUM") >= first) & (pl.col("WEEK_NUM") <= last))
        bins = fit_all_bins(fit, features)
        card = fit_scorecard(fit, bins, features)
        chosen = uncorrelated(fit, bins, features)
        trials = []
        for j, extra in enumerate(GRID):
            if fixed and j != fixed["config"]:
                continue
            params = lgb_params(fit.height, extra)
            rounds, stop_auc = ((fixed["rounds"][i], None) if fixed
                                else find_rounds(fit, chosen, levels, params, max_rounds))
            booster = train_lgbm(fit, chosen, levels, params, rounds)
            trials.append({"config": j, "rounds": rounds, "stop_auc": stop_auc,
                           "p": predict_lgbm(booster, check, chosen, levels),
                           "used": [f for f, g in zip(chosen, booster.feature_importance("gain")) if g > 0]})
            print("fold", i, "config", j, "rounds", rounds, flush=True)
        folds.append({"week": check["WEEK_NUM"].to_numpy(), "y": check["target"].to_numpy(),
                      "scorecard": predict_scorecard(card, check), "trials": trials})
    return folds


def pooled(folds, predictions):
    """Weekly Gini and stability over all folds. No pooled AUC: each fold has its own score scale."""
    y, week = (np.concatenate([f[k] for f in folds]) for k in ("y", "week"))
    out = evaluate(y, np.concatenate(predictions), week)
    del out["overall"]
    out["by_fold"] = [scores(f["y"], p) for f, p in zip(folds, predictions)]
    return out


def study(train, demo, max_rounds=3000):
    if train["WEEK_NUM"].max() > LAST_TRAIN_WEEK:
        raise ValueError("phase 2a takes train weeks only")
    features = [c for c in train.columns if c not in NOT_PREDICTORS]
    text = [f for f in features if train.schema[f] == pl.String]
    levels = fit_levels(train, text)
    train = pool(train, levels)
    removed = {"proxy": proxy_audit(train, features, demo)}
    features = [f for f in features if f not in removed["proxy"]]
    removed["empty_or_constant"] = too_empty_or_constant(train, features)
    features = [f for f in features if f not in removed["empty_or_constant"]]
    removed["psi"] = unstable(train, features)
    features = [f for f in features if f not in removed["psi"]]
    bins = fit_all_bins(train, features)
    removed["review"] = review_list(train, features, bins)
    features = [f for f in features if f not in removed["review"]]
    train = train.select("case_id", "WEEK_NUM", "target", *features)
    levels = {f: v for f, v in levels.items() if f in features}
    print("features after screens", len(features), flush=True)

    folds = out_of_fold(train, features, levels, max_rounds)
    stop = [np.mean([f["trials"][j]["stop_auc"] for f in folds]) for j in range(len(GRID))]
    best = int(np.argmax(stop))
    picked = [f["trials"][best] for f in folds]
    oof = {"scorecard": pooled(folds, [f["scorecard"] for f in folds]),
           "lgbm": pooled(folds, [t["p"] for t in picked])}

    blanked = [f"static_0__{c}" for c in BLANK_IF_LATE["static_0"]]
    blanked = [f for f in blanked if f in features]
    ablation = None
    if blanked:
        rest = [f for f in features if f not in blanked]
        again = out_of_fold(train, rest, levels, max_rounds,
                            fixed={"config": best, "rounds": [t["rounds"] for t in picked]})
        ablation = {"dropped": blanked,
                    "stability": {"scorecard": pooled(again, [f["scorecard"] for f in again])["stability"],
                                  "lgbm": pooled(again, [f["trials"][0]["p"] for f in again])["stability"]}}

    card = fit_scorecard(train, {f: bins[f] for f in features}, features)
    chosen = uncorrelated(train, bins, features)
    used = set().union(*[t["used"] for t in picked])
    removed["correlated"] = [f for f in features if f not in chosen]
    removed["no_gain"] = [f for f in chosen if f not in used]
    chosen = [f for f in chosen if f in used]
    params = lgb_params(train.height, GRID[best])
    rounds = int(np.median([t["rounds"] for t in picked]))
    booster = train_lgbm(train, chosen, levels, params, rounds)
    lgbm_levels = {f: levels[f] for f in chosen if f in levels}
    gain = booster.feature_importance("gain")
    order = np.argsort(-gain)

    y = train["target"].to_numpy()
    fitted = {"scorecard": predict_scorecard(card, train),
              "lgbm": predict_lgbm(booster, train, chosen, levels)}
    config = {
        "scorecard": card,
        "lgbm": {"features": chosen, "levels": lgbm_levels, "params": params, "rounds": rounds},
        "levels": {f: levels[f] for f in card["features"] if f in levels},
        "oof_stability": {m: oof[m]["stability"] for m in oof},
        "train_gini": {m: scores(y, p)["gini"] for m, p in fitted.items()},
    }
    report = {
        "rows": train.height,
        "removed": removed,
        "feature_counts": {"scorecard": len(card["features"]), "lgbm": len(chosen)},
        "folds": [{"rounds": [t["rounds"] for t in f["trials"]], "stop_auc": [t["stop_auc"] for t in f["trials"]]}
                  for f in folds],
        "chosen_config": GRID[best],
        "oof": oof,
        "train_in_sample": {m: evaluate(y, p, train["WEEK_NUM"].to_numpy()) for m, p in fitted.items()},
        "ablation_without_blanked_static_dates": ablation,
        "iv": {f: bins[f]["iv"] for f in card["features"]},
        "top_gain": {chosen[i]: float(gain[i] / gain.sum()) for i in order[:25]},
        "predicts_demographics": {
            "scorecard": predictability(train, card["features"], config["levels"], demo),
            "lgbm": predictability(train, chosen, lgbm_levels, demo)},
    }
    return report, config


def run(root, out_path, min_cell=20):
    table, _ = build(root, rules=True, last_week=LAST_TRAIN_WEEK)
    base = table.select("case_id", "date_decision")
    report, config = study(table, load_demo(root, base))
    import lightgbm
    import sklearn
    smallest = min(w["cases"] for m in report["train_in_sample"].values() for w in m["by_week"])
    if smallest < min_cell:
        raise ValueError(f"a weekly cell has fewer than {min_cell} cases")
    report["versions"] = {"lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
                          "polars": pl.__version__, "numpy": np.__version__}
    with open(out_path, "w") as f:
        json.dump({"report": report, "config": config}, f)
    print("done", report["feature_counts"])
