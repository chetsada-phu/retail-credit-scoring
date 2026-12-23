"""Fairness audit of the frozen LightGBM. Descriptive only. Method: docs/plan.md, section 12."""
import json

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from rcs.features import build, load_base, shard_paths
from rcs.metrics import scores
from rcs.models import matrix, refit_frozen
from rcs.phase2a import load_demo
from rcs.phase3 import apply_calibration
from rcs.screens import pool

SMALL_CASES, SMALL_DEFAULTS, SEED = 500, 50, 2026
BANDS = [(25, "under 25"), (35, "25-34"), (45, "35-44"), (55, "45-54"), (65, "55-64"), (101, "65 and over")]
WINDOWS = {"validation": (56, 69), "test": (70, 91)}


def age_band(age):
    out = np.full(len(age), "unknown", dtype=object)
    low = 18
    for high, label in BANDS:
        out[(age >= low) & (age < high)] = label
        low = high
    return out.astype(str)


def wilson(k, n, z=1.959964):
    rate, denom = k / n, 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def proportion(flags, min_cell):
    """Hidden when either side of the split is under the minimum."""
    k, n = int(flags.sum()), len(flags)
    if min(k, n - k) < min_cell:
        return None
    low, high = wilson(k, n)
    return {"value": k / n, "low": low, "high": high, "n": n}


def interval(value, draws):
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(value), "low": float(low), "high": float(high)}


def group_figures(y, p, approved, reps, min_cell):
    """Public figures, plus bootstrap draws for the gaps against the reference group."""
    cases, defaults = len(y), int(y.sum())
    out = {"cases": cases, "small": cases < SMALL_CASES or defaults < SMALL_DEFAULTS}
    if cases < min_cell:
        return {"cases": None, "small": True}, {}
    good = y == 0
    out["approval_rate"] = proportion(approved, min_cell)
    out["predicted_pd"] = float(p.mean())
    rng = np.random.default_rng(SEED)
    draws = {}
    if out["approval_rate"]:
        draws["approval_rate"] = rng.binomial(cases, approved.mean(), reps) / cases
    enough = min(defaults, cases - defaults) >= min_cell
    out["defaults"] = defaults if enough else None
    for key in ("approval_non_defaulters", "observed_default_rate", "predicted_over_observed", "auc"):
        out[key] = None
    if not enough:
        return out, draws
    out["approval_non_defaulters"] = proportion(approved[good], min_cell)
    out["observed_default_rate"] = proportion(y == 1, min_cell)
    if out["approval_non_defaulters"]:
        draws["approval_non_defaulters"] = rng.binomial(int(good.sum()), approved[good].mean(), reps) / good.sum()
    draws["observed_default_rate"] = rng.binomial(cases, y.mean(), reps) / cases
    auc, ratio = np.empty(reps), np.empty(reps)
    for b in range(reps):
        i = rng.integers(0, cases, cases)
        auc[b] = roc_auc_score(y[i], p[i])
        ratio[b] = p[i].mean() / y[i].mean()
    out["auc"] = interval(roc_auc_score(y, p), auc)
    out["predicted_over_observed"] = interval(p.mean() / y.mean(), ratio)
    draws["auc"], draws["predicted_over_observed"] = auc, ratio
    return out, draws


def audit(y, p, groups, cutoff, reps=500, min_cell=20):
    approved = p < cutoff
    result = {"all": group_figures(y, p, approved, reps, min_cell)[0]}
    for dimension, labels in groups.items():
        figures = {}
        for n, label in enumerate(sorted(set(labels))):
            here = labels == label
            figures[label] = group_figures(y[here], p[here], approved[here], reps, min_cell)
        known = [g for g in figures if g != "unknown"] or list(figures)
        reference = max(known, key=lambda g: (labels == g).sum())
        base, base_draws = figures[reference]
        for label, (public, draws) in figures.items():
            if label == reference or public["cases"] is None:
                continue
            gaps = {}
            for key, values in draws.items():
                if key in base_draws:
                    # groups do not overlap, so their draws are independent; shift by a distinct order
                    other = np.random.default_rng(SEED + 1).permutation(base_draws[key])
                    value = public[key]["value"] - base[key]["value"]
                    gaps[key] = interval(value, values - other)
            public["gap_vs_reference"] = gaps
        result[dimension] = {label: public for label, (public, _) in figures.items()}
        result.setdefault("reference", {})[dimension] = reference
    return result


def recorded_gender(root, base):
    lf = pl.concat([pl.scan_parquet(p) for p in shard_paths(root, "person_1")])
    sex = (lf.filter(pl.col("num_group1") == 0).select("case_id", "sex_738L")
           .join(base.lazy().select("case_id"), on="case_id").collect())
    unexpected = set(sex["sex_738L"].drop_nulls().unique()) - {"F", "M"}
    if unexpected:
        raise ValueError(f"unexpected gender codes: {len(unexpected)}")
    return sex.select("case_id", gender=pl.col("sex_738L").replace_strict({"F": "female", "M": "male"}, default=None))


def check(label, got, expected, tolerance):
    if abs(got - expected) > tolerance:
        raise ValueError(f"{label} did not reproduce: {got} vs {expected}")


def report_for(table, who, cfg, expected, reps=500, min_cell=20):
    """who: case_id, gender, age. It is joined after scoring and never reaches the model."""
    lgbm = cfg["lgbm"]
    train, _, booster = refit_frozen(table, cfg)
    levels = {**cfg["levels"], **lgbm["levels"]}
    scored = {}
    for window, (first, last) in WINDOWS.items():
        rows = pool(table.select(train.columns).filter(pl.col("WEEK_NUM").is_between(first, last)), levels)
        raw = booster.predict(matrix(rows, lgbm["features"], lgbm["levels"]), raw_score=True)
        p = apply_calibration(cfg["frozen"]["calibration"], raw)
        y = rows["target"].to_numpy().astype(int)
        want = expected[window]
        check(f"{window} Gini", scores(y, p)["gini"], want["gini"], 1e-4)
        check(f"{window} approval rate", float((p < cfg["frozen"]["cutoff"]).mean()), want["approval_rate"], 1e-6)
        check(f"{window} declined", int((p >= cfg["frozen"]["cutoff"]).sum()), want["declined"], 0)
        scored[window] = (rows.select("case_id"), y, p)
    out = {}
    for window, (ids, y, p) in scored.items():  # only after both windows reproduced
        joined = ids.join(who, on="case_id", how="left", maintain_order="left")
        if joined["case_id"].to_list() != ids["case_id"].to_list():
            raise ValueError("joining the groups changed the rows")
        groups = {"gender": joined["gender"].fill_null("unknown").to_numpy().astype(str),
                  "age": age_band(joined["age"].fill_null(np.nan).to_numpy())}
        out[window] = audit(y, p, groups, cfg["frozen"]["cutoff"], reps, min_cell)
    return out


def run(root, out_path, min_cell=20):
    table, _ = build(root, rules=True, last_week=91, unlock_test=True)
    base = load_base(root, 91, unlock_test=True)
    who = load_demo(root, base).select("case_id", "age").join(
        recorded_gender(root, base), on="case_id", how="full", coalesce=True)
    report = report_for(table, who, CONFIG, EXPECTED, min_cell=min_cell)  # both written in by kernels/build.py
    with open(out_path, "w") as f:
        json.dump(report, f)
    print("done")
