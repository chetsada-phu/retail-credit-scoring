"""WoE scorecard and LightGBM. Everything here is fitted on the rows it is given."""
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from rcs.features import LAST_TRAIN_WEEK, LAST_VAL_WEEK
from rcs.metrics import scores
from rcs.screens import as_array, pool, prune_correlated
from rcs.woe import apply_bins, fit_bins

SEED = 2026
IV_MIN, IV_MAX, MAX_SCORECARD, MAX_VIF = 0.02, 0.5, 30, 5.0
SAMPLE = 200_000
STOP_WEEKS = 4  # early stopping uses the last weeks of the fit window, never the evaluation weeks
GRID = [{"num_leaves": 31}, {"num_leaves": 63}]


def fit_all_bins(frame, features):
    y = frame["target"].to_numpy()
    return {f: fit_bins(as_array(frame, f), y) for f in features}


def woe_matrix(frame, bins, features):
    if not features:
        return np.empty((frame.height, 0), dtype=np.float32)
    return np.column_stack([apply_bins(bins[f], as_array(frame, f)) for f in features])


def sample_of(frame):
    if frame.height <= SAMPLE:
        return frame
    rows = np.sort(np.random.default_rng(SEED).choice(frame.height, SAMPLE, replace=False))
    return frame[rows]


def uncorrelated(frame, bins, candidates):
    values = woe_matrix(sample_of(frame), bins, candidates)
    return prune_correlated(values, candidates, {f: bins[f]["iv"] for f in candidates})


def fit_scorecard(frame, bins, features):
    candidates = [f for f in features if IV_MIN <= bins[f]["iv"] <= IV_MAX]
    kept = uncorrelated(frame, bins, candidates)[:MAX_SCORECARD]
    y = frame["target"].to_numpy()
    while kept:
        x = woe_matrix(frame, bins, kept)
        model = LogisticRegression(C=1.0, max_iter=1000).fit(x, y)
        coef = model.coef_[0]
        if coef.max() >= 0:  # WoE is higher for safer bins, so every coefficient must be negative
            kept.pop(int(np.argmax(coef)))
            continue
        if len(kept) > 1:
            corr = np.corrcoef(woe_matrix(sample_of(frame), bins, kept), rowvar=False)
            vif = np.diag(np.linalg.pinv(corr))
            if vif.max() >= MAX_VIF:
                kept.pop(int(np.argmax(vif)))
                continue
        return {"features": kept, "bins": {f: bins[f] for f in kept},
                "coef": [float(c) for c in coef], "intercept": float(model.intercept_[0])}
    raise ValueError("no feature passed the scorecard rules")


def predict_scorecard(model, frame):
    z = woe_matrix(frame, model["bins"], model["features"]) @ np.array(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-z))


def matrix(frame, features, levels):
    """Float32 matrix. Text becomes its position in the train levels, unseen text becomes 'other'."""
    out = np.empty((frame.height, len(features)), dtype=np.float32)
    for i, name in enumerate(features):
        if name in levels:
            known = [v for v in levels[name] if v != "other"] + ["other"]
            lookup = {v: k for k, v in enumerate(known)}
            out[:, i] = [np.nan if v is None else lookup.get(v, lookup["other"])
                         for v in frame[name].to_list()]
        else:
            out[:, i] = as_array(frame, name)
    return out


def lgb_params(rows, extra):
    return {"objective": "binary", "metric": "auc", "learning_rate": 0.05,
            "min_data_in_leaf": min(500, max(20, rows // 200)), "feature_fraction": 0.7,
            "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": SEED,
            "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbosity": -1, **extra}


def dataset(frame, features, levels):
    categorical = [i for i, f in enumerate(features) if f in levels]
    return lgb.Dataset(matrix(frame, features, levels), label=frame["target"].to_numpy(),
                       categorical_feature=categorical, free_raw_data=True)


def find_rounds(frame, features, levels, params, max_rounds):
    """Tree count from early stopping on the last STOP_WEEKS of the frame."""
    cut = frame["WEEK_NUM"].max() - STOP_WEEKS
    fit, stop = frame.filter(pl.col("WEEK_NUM") <= cut), frame.filter(pl.col("WEEK_NUM") > cut)
    train = dataset(fit, features, levels)
    booster = lgb.train(params, train, max_rounds, valid_sets=[dataset(stop, features, levels).set_reference(train)],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster.best_iteration, booster.best_score["valid_0"]["auc"]


def train_lgbm(frame, features, levels, params, rounds):
    return lgb.train(params, dataset(frame, features, levels), rounds)


def predict_lgbm(booster, frame, features, levels):
    return booster.predict(matrix(frame, features, levels))


def refit_frozen(table, config):
    """Rebuild both frozen models from train and check they match what Phase 2a saw."""
    lgbm = config["lgbm"]
    levels = {**config["levels"], **lgbm["levels"]}
    table = pool(table.select("case_id", "WEEK_NUM", "target",
                              *dict.fromkeys(config["scorecard"]["features"] + lgbm["features"])), levels)
    train = table.filter(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK)
    validation = table.filter(pl.col("WEEK_NUM").is_between(LAST_TRAIN_WEEK + 1, LAST_VAL_WEEK))
    booster = train_lgbm(train, lgbm["features"], lgbm["levels"], lgbm["params"], lgbm["rounds"])
    for name, p in [("scorecard", predict_scorecard(config["scorecard"], train)),
                    ("lgbm", predict_lgbm(booster, train, lgbm["features"], lgbm["levels"]))]:
        gini = scores(train["target"].to_numpy(), p)["gini"]
        if abs(gini - config["train_gini"][name]) > 1e-4:
            raise ValueError(f"{name} did not reproduce: train Gini {gini} vs {config['train_gini'][name]}")
    return train, validation, booster
