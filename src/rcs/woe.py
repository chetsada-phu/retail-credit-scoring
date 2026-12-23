"""Weight of evidence bins. WoE = ln(share of goods / share of bads), so higher means safer."""
import numpy as np

MIN_SHARE = 0.05
MIN_CELL = 20


def woe_of(n, bad, total_n, total_bad):
    n, bad = np.asarray(n, float), np.asarray(bad, float)
    good_share = (n - bad + 0.5) / (total_n - total_bad + 0.5)
    bad_share = (bad + 0.5) / (total_bad + 0.5)
    return np.log(good_share / bad_share)


def merge_bins(n, bad, edges, min_n):
    """Merge neighbours until every bin is large enough and the bad rate is monotonic."""
    n, bad, edges = list(n), list(bad), list(edges)
    rates = np.array(bad) / np.maximum(n, 1)
    rising = np.corrcoef(np.arange(len(n)), rates)[0, 1] >= 0 if len(n) > 1 else True

    def join(i):  # bins i and i+1
        n[i:i + 2] = [n[i] + n[i + 1]]
        bad[i:i + 2] = [bad[i] + bad[i + 1]]
        del edges[i]

    while len(n) > 1 and min(n) < min_n:
        i = int(np.argmin(n))
        join(i - 1 if i == len(n) - 1 or (i > 0 and n[i - 1] <= n[i + 1]) else i)
    i = 0
    while i < len(n) - 1:
        left, right = bad[i] / n[i], bad[i + 1] / n[i + 1]
        if (right <= left) if rising else (right >= left):
            join(i)
            i = max(i - 1, 0)
        else:
            i += 1
    return n, bad, edges


def fit_bins(x, y):
    """x is a float array (nan = missing) or an object array of strings (None = missing)."""
    y = np.asarray(y)
    total_n, total_bad = len(y), int(y.sum())
    min_n = max(MIN_SHARE * total_n, MIN_CELL)
    if x.dtype == object:
        missing = np.array([v is None for v in x])
        values, codes = np.unique(x[~missing].astype(str), return_inverse=True)
        n, bad = np.bincount(codes, minlength=len(values)), np.bincount(codes, y[~missing], len(values))
        large = n >= min_n
        out = {"kind": "category", "levels": [str(v) for v in values[large]]}
        n_out, bad_out = list(n[large]), list(bad[large])
        other_n, other_bad = n[~large].sum(), bad[~large].sum()
        out["other_woe"] = (float(woe_of(other_n, other_bad, total_n, total_bad))
                            if other_n >= MIN_CELL else 0.0)
        cells = n_out + ([other_n] if other_n >= MIN_CELL else [])
        cell_bad = bad_out + ([other_bad] if other_n >= MIN_CELL else [])
    else:
        missing = np.isnan(x)
        present, target = x[~missing], y[~missing]
        edges = (np.unique(np.quantile(present, np.linspace(0, 1, 21)[1:-1])) if len(present)
                 else np.array([]))
        codes = np.searchsorted(edges, present, side="right")
        n = np.bincount(codes, minlength=len(edges) + 1)
        bad = np.bincount(codes, target, len(edges) + 1)
        keep = n > 0  # an edge at the minimum leaves an empty first bin
        filled = np.flatnonzero(keep)
        edges = edges[filled[1:] - 1]  # one edge below every filled bin except the first
        n_out, bad_out, edges = merge_bins(n[keep], bad[keep], edges, min_n) if len(present) else ([], [], [])
        out = {"kind": "number", "edges": [float(e) for e in edges]}
        cells, cell_bad = n_out, bad_out
    missing_n, missing_bad = int(missing.sum()), int(y[missing].sum())
    shown = missing_n >= MIN_CELL
    out["woe"] = [float(w) for w in woe_of(n_out, bad_out, total_n, total_bad)]
    out["counts"] = [int(v) for v in n_out]
    out["missing_woe"] = float(woe_of(missing_n, missing_bad, total_n, total_bad)) if shown else 0.0
    out["missing_count"] = missing_n if shown else None
    all_n = np.array(cells + ([missing_n] if shown else []), float)
    all_bad = np.array(cell_bad + ([missing_bad] if shown else []), float)
    good_share = (all_n - all_bad) / max(total_n - total_bad, 1)
    bad_share = all_bad / max(total_bad, 1)
    out["iv"] = float(np.sum((good_share - bad_share) * woe_of(all_n, all_bad, total_n, total_bad)))
    return out


def apply_bins(bins, x):
    if bins["kind"] == "category":
        lookup = dict(zip(bins["levels"], bins["woe"]))
        return np.array([bins["missing_woe"] if v is None else lookup.get(str(v), bins["other_woe"])
                         for v in x], dtype=np.float32)
    table = np.array(bins["woe"] or [0.0], dtype=np.float32)
    out = table[np.searchsorted(bins["edges"], np.nan_to_num(x), side="right")]
    out[np.isnan(x)] = bins["missing_woe"]
    return out
