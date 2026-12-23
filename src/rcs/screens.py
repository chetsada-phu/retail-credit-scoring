"""Label-free screens, the proxy audit and correlation pruning. Train rows only."""
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

MAX_MISSING, MAX_TOP_SHARE, MAX_PSI, MIN_LEVEL_SHARE = 0.95, 0.995, 0.25, 0.01
MAX_AGE_CORR, MAX_GROUP_AUC, MAX_PAIR_CORR = 0.4, 0.65, 0.8


def as_array(frame, name):
    """Float array with nan for numbers and booleans, object array with None for text."""
    column = frame[name]
    if column.dtype == pl.String:
        return column.to_numpy().astype(object)
    return column.cast(pl.Float32).fill_null(np.nan).to_numpy()


def too_empty_or_constant(train, features):
    out = []
    for name in features:
        column = train[name]
        if column.null_count() / len(column) > MAX_MISSING:
            out.append(name)
        elif column.value_counts()["count"].max() / len(column) >= MAX_TOP_SHARE:
            out.append(name)
    return out


def psi(reference, current):
    """Population stability index with its own bin for missing values."""
    if reference.dtype == object:
        keys = sorted({v for v in reference if v is not None})
        lookup = {k: i for i, k in enumerate(keys)}

        def code(x):
            return np.array([len(keys) + 1 if v is None else lookup.get(v, len(keys)) for v in x])
        size = len(keys) + 2
    else:
        present = reference[~np.isnan(reference)]
        edges = np.unique(np.quantile(present, np.linspace(0, 1, 11)[1:-1])) if len(present) else []

        def code(x):
            return np.where(np.isnan(x), len(edges) + 1, np.searchsorted(edges, x, side="right"))
        size = len(edges) + 2
    a = np.clip(np.bincount(code(reference), minlength=size) / len(reference), 1e-4, None)
    b = np.clip(np.bincount(code(current), minlength=size) / len(current), 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def unstable(train, features):
    """PSI above the limit between the first and second half of train (weeks 0-27 vs 28-55)."""
    early, late = train.filter(pl.col("WEEK_NUM") <= 27), train.filter(pl.col("WEEK_NUM") > 27)
    return [f for f in features if psi(as_array(early, f), as_array(late, f)) > MAX_PSI]


def fit_levels(train, columns):
    out = {}
    for name in columns:
        counts = train[name].drop_nulls().value_counts()
        kept = counts.filter(pl.col("count") >= MIN_LEVEL_SHARE * train.height)[name]
        out[name] = sorted(kept.to_list())
    return out


def pool(frame, levels):
    return frame.with_columns(
        pl.when(pl.col(c).is_null() | pl.col(c).is_in(v)).then(pl.col(c)).otherwise(pl.lit("other")).alias(c)
        for c, v in levels.items())


def out_of_fold_rate(levels, target, fold):
    """Each row gets the mean target of its level in the other folds."""
    out = np.full(len(target), target.mean())
    codes = np.unique(levels.astype(str), return_inverse=True)[1]
    for k in range(5):
        fit = fold != k
        n = np.bincount(codes[fit], minlength=codes.max() + 1)
        total = np.bincount(codes[fit], target[fit], codes.max() + 1)
        rate = np.where(n > 0, total / np.maximum(n, 1), target[fit].mean())
        out[~fit] = rate[codes[~fit]]
    return out


def proxy_audit(train, features, demo):
    """Features that track age, gender or marital status too closely. demo never joins the model."""
    joined = train.select("case_id").join(demo, on="case_id", how="left", maintain_order="left")
    who = {k: joined[k].cast(pl.Float64).fill_null(np.nan).to_numpy() for k in ("age", "female", "married")}
    fold = joined["case_id"].to_numpy() % 5
    found = {}
    for name in features:
        x = as_array(train, name)
        text = x.dtype == object
        present = np.array([v is not None for v in x]) if text else ~np.isnan(x)
        for kind, value in who.items():
            keep = present & ~np.isnan(value)
            if keep.sum() < 100 or np.ptp(value[keep]) == 0:
                continue
            score = out_of_fold_rate(x[keep], value[keep], fold[keep]) if text else x[keep]
            if np.ptp(score) == 0:
                continue
            if kind == "age":
                strength = abs(np.corrcoef(rankdata(score), rankdata(value[keep]))[0, 1])
                hit = strength >= MAX_AGE_CORR
            else:
                strength = roc_auc_score(value[keep], score)
                hit = strength >= MAX_GROUP_AUC or strength <= 1 - MAX_GROUP_AUC
            if hit:
                found[name] = {"tracks": kind, "strength": float(strength)}
                break
    return found


def prune_correlated(values, names, iv):
    """values: rows x features, no nulls (WoE). Of a correlated pair the higher IV stays."""
    if not names:
        return []
    ranks = np.column_stack([rankdata(values[:, i]) for i in range(values.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.abs(np.atleast_2d(np.corrcoef(ranks, rowvar=False))))
    kept = []
    for i in sorted(range(len(names)), key=lambda i: (-iv[names[i]], names[i])):
        if all(corr[i, j] <= MAX_PAIR_CORR for j in kept):
            kept.append(i)
    return [names[i] for i in kept]
