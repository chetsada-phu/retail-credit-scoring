"""Seeded synthetic data with signal, gaps, a proxy, a source switch and a new category."""
import datetime as dt

import numpy as np
import polars as pl


def make_model_frame(n=6000, weeks=70, seed=0):
    rng = np.random.default_rng(seed)
    week = np.sort(rng.integers(0, weeks, n))
    female = rng.integers(0, 2, n)
    age = rng.uniform(20, 70, n)
    married = rng.integers(0, 2, n)
    risk = rng.normal(size=n)
    target = (rng.random(n) < 1 / (1 + np.exp(-(1.3 * risk - 2.0)))).astype(np.int8)
    strong = risk + rng.normal(scale=1.6, size=n)
    city = rng.choice(["a", "b", "c"], n).astype(object)
    city[(week > 55) & (rng.random(n) < 0.2)] = "new"
    gappy = np.where(rng.random(n) < 0.3, None, (risk + rng.normal(scale=2, size=n)).astype(object))
    table = pl.DataFrame({
        "case_id": np.arange(n), "WEEK_NUM": week, "target": target,
        "strong": strong, "copy_of_strong": strong * 2 + 1,
        "gappy": pl.Series(gappy.tolist(), dtype=pl.Float64),
        "noise": rng.normal(size=n),
        "city": city.tolist(),
        "almost_empty": pl.Series([1.0 if i % 100 == 0 else None for i in range(n)]),
        "constant": np.ones(n),
        "switched": pl.Series([None if w >= 28 else float(v) for w, v in zip(week, rng.normal(size=n))]),
        "gender_proxy": female + rng.normal(scale=0.1, size=n),
        "age_proxy_text": [f"band{int(a // 10)}" for a in age],
        "leak": target + rng.normal(scale=0.05, size=n),
    })
    demo = pl.DataFrame({"case_id": np.arange(n), "age": age, "female": female.astype(float),
                         "married": married.astype(float)})
    return table, demo


def make_root(root, n=4000, seed=1):
    """Competition-shaped files over weeks 0 to 75, for running the built kernel scripts."""
    from fixtures import make_root as tiny, write

    tiny(root)
    table, demo = make_model_frame(n, weeks=76, seed=seed)
    ids, day = table["case_id"].to_list(), dt.date(2019, 3, 10)
    week = table["WEEK_NUM"].to_list()
    write(root, "base", [pl.DataFrame({
        "case_id": ids, "date_decision": [str(day)] * n, "MONTH": [201901 + w // 8 for w in week],
        "WEEK_NUM": week, "target": table["target"]})])
    write(root, "static_0", [table.select("case_id", amt_1A="strong", amt_2A="gappy", code_1M="city",
                                          num_3L="noise", num_4L="switched")])
    write(root, "static_cb_0", [table.select("case_id", pmtssum_45A="noise")])
    born = [str(day - dt.timedelta(days=int(a * 365.25))) for a in demo["age"]]
    write(root, "person_1", [pl.DataFrame({
        "case_id": ids, "num_group1": [0] * n, "mainoccupationinc_384A": table["gender_proxy"],
        "birth_259D": born, "sex_738L": ["F" if f else "M" for f in demo["female"]],
        "familystate_447L": ["MARRIED" if m else "SINGLE" for m in demo["married"]]})])
    return root
