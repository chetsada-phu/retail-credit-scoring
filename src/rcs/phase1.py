"""Aggregate report: default rate and missingness over time. No rows, no case ids."""
import json
import re

import polars as pl

from rcs.features import LAST_TRAIN_WEEK, build

NOT_FEATURES = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"]
LATEST_DATE = re.compile(r"\dD(__max|__days_max__max)?$")  # the latest value of a date column


def single_feature_auc(train, features, min_cell):
    """AUC of each numeric feature alone, on rows where it has a value. A leakage screen."""
    out = {}
    for name in features:
        if not (train.schema[name].is_numeric() or train.schema[name] == pl.Boolean):
            continue
        rows = train.select(name, "target").drop_nulls()
        positives = int(rows["target"].sum())
        negatives = rows.height - positives
        if min(positives, negatives) < min_cell:
            continue
        ranks = rows[name].cast(pl.Float64).rank("average")
        rank_sum = ranks.filter(rows["target"] == 1).sum()
        out[name] = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return out


def default_rate_by_late_date(train, features, min_cell):
    """Default rate split by whether a case's latest date falls after the decision."""
    out = {}
    train = train.with_columns(pl.col("target").mean().over("MONTH").alias("month_rate"))
    for name in filter(LATEST_DATE.search, features):
        groups = {}
        for label, keep in [("after", pl.col(name) > 0), ("not_after", pl.col(name) <= 0)]:
            rows = train.filter(keep)
            groups[label] = {"cases": rows.height, "default_rate": rows["target"].mean(),
                             "rate_from_month_mix": rows["month_rate"].mean()}
        sizes = [g["cases"] for g in groups.values()]
        if groups["after"]["cases"] and (min_cell <= 1 or min(sizes) >= min_cell):
            out[name] = groups
    return out


def by_period(table, period, min_cell):
    out = (table.group_by(period)
           .agg(cases=pl.len(), default_rate=pl.col("target").mean())
           .sort(period))
    if out["cases"].min() < min_cell:
        raise ValueError(f"a {period} cell has fewer than {min_cell} cases")
    return out.to_dicts()


def run(root, out_path, min_cell=20):
    table, stats = build(root, rules=False)  # Phase 1 describes the data as delivered
    features = [c for c in table.columns if c not in NOT_FEATURES]
    window = (pl.when(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK).then(pl.lit("train"))
              .otherwise(pl.lit("validation")).alias("window"))
    nulls = [pl.col(c).is_null().mean().alias(c) for c in features]
    by_window = table.group_by(window).agg(nulls).to_dicts()
    missing_month = table.group_by("MONTH").agg(nulls).sort("MONTH")
    coverage = (stats["coverage"].join(table.select("case_id", "MONTH"), on="case_id")
                .group_by("MONTH").agg(pl.exclude("case_id").mean()).sort("MONTH"))
    train = table.filter(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK)
    report = {
        "polars": pl.__version__,
        "rows": table.height,
        "features": len(features),
        "dtypes": {str(k): v for k, v in
                   pl.Series([str(table.schema[c]) for c in features]).value_counts().iter_rows()},
        "by_week": by_period(table, "WEEK_NUM", min_cell),
        "by_month": by_period(table, "MONTH", min_cell),
        "coverage_by_month": coverage.to_dicts(),
        "missing_by_window": {c: {w["window"]: w[c] for w in by_window} for c in features},
        "missing_by_month": missing_month.to_dict(as_series=False),
        "after_decision": stats["after_decision"],
        "unparsed_dates": stats["unparsed_dates"],
        "train_auc": single_feature_auc(train, features, min_cell),
        "default_rate_by_late_date": default_rate_by_late_date(train, features, min_cell),
    }
    with open(out_path, "w") as f:
        json.dump(report, f)
    print("rows", table.height, "features", len(features))
