"""Schema probe. Writes metadata and aggregate counts only: no rows, no target values."""
import glob
import json
import re

import polars as pl

GROUPS = [
    "base", "static_0", "static_cb_0", "applprev_1", "other_1", "tax_registry_a_1",
    "tax_registry_b_1", "tax_registry_c_1", "credit_bureau_a_1", "credit_bureau_b_1",
    "deposit_1", "person_1", "debitcard_1", "applprev_2", "person_2",
    "credit_bureau_a_2", "credit_bureau_b_2",
]
ROOT = glob.glob("/kaggle/input/**/train_base.parquet", recursive=True)[0].rsplit("/", 2)[0]


def files(split, group):
    pattern = re.compile(rf"{split}_{group}(_\d+)?\.parquet")
    return sorted(f for f in glob.glob(f"{ROOT}/{split}/*.parquet")
                  if pattern.fullmatch(f.rsplit("/", 1)[1]))


def schema(paths):
    out = {}
    for path in paths:
        for col, dtype in pl.read_parquet_schema(path).items():
            out.setdefault(col, set()).add(str(dtype))
    return {col: "|".join(sorted(d)) for col, d in out.items()}


result = {"tables": {}}
for group in GROUPS:
    train, test = files("train", group), files("test", group)
    assert train, group
    train_schema, test_schema = schema(train), schema(test)
    ids = [pl.read_parquet(f, columns=["case_id"]).to_series() for f in train]
    all_ids = pl.concat(ids)
    result["tables"][group] = {
        "shards": len(train),
        "rows": len(all_ids),
        "cases": all_ids.n_unique(),
        "cases_split_across_shards": sum(s.n_unique() for s in ids) - all_ids.n_unique(),
        "columns": train_schema,
        "test_dtype_mismatch": {c: [t, test_schema.get(c)] for c, t in train_schema.items()
                                if c != "target" and test_schema.get(c) != t},
    }

base = pl.read_parquet(files("train", "base"), columns=["case_id", "WEEK_NUM", "MONTH", "date_decision"])
result["base_case_id_unique"] = base["case_id"].n_unique() == len(base)
result["weeks"] = (base.group_by("WEEK_NUM")
                   .agg(cases=pl.len(), first_date=pl.col("date_decision").min(),
                        last_date=pl.col("date_decision").max())
                   .sort("WEEK_NUM").to_dicts())

with open("/kaggle/working/schema.json", "w") as f:
    json.dump(result, f, default=str)
print("tables", len(result["tables"]), "weeks", len(result["weeks"]))
