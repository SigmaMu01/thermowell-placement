"""Greedy backward elimination with mandatory chains at utility entries, under three acceptance criteria.

Criteria (per removed chain, |ΔT| at depths >= 1 m; the set is acceptable when every removed chain passes):
  year_max   — max over the whole year <= 1 °C
  season_max — max over the thaw season <= 1 °C
  P95        — 95th percentile over the year <= 1 °C
The greedy objective matches the criterion. Mandatory chains are never removed.

Usage: python3 elimination_mandatory.py <dataset> <variant> <method> [season_pad_days]
"""

import json
import pickle
import sys
import warnings

import numpy as np

from common import RESULTS, datasets
from methods import predict_profiles

warnings.filterwarnings("ignore")

PILE_ZONE_M = 1.0
THRESHOLD_C = 1.0
SEASON_SHARE = 0.25
CRITERIA = ("year_max", "season_max", "P95")
METHODS = ("legacy_rbf", "imq_tuned", "tin")

# Zoi 68: 45-3 is next to the utility entry on zoi-68-scheme.jpg. The school SVG and scheme show no entries;
# the "51-4" variant pins the chain whose data look like a local heat source (thaws from 8 May to 14 Dec).
VARIANTS = {
    "zoi": {"pipe": ["45-3"], "none": []},
    "school": {"none": [], "51-4": ["51-4"]},
}


def thaw_season(ds, pad_days=0):
    """Days between the first and last day on which >= 25 % of chains have T >= 0 °C somewhere at >= 1 m,
    widened by pad_days on both sides."""
    pos = []
    for c in ds.chains:
        t = ds.temps[c][ds.depths[c] >= PILE_ZONE_M]
        pos.append(np.nanmax(np.where(np.isnan(t), -99.0, t), axis=0) >= 0)
    share = np.mean(pos, axis=0)
    idx = np.where(share >= SEASON_SHARE)[0]
    mask = np.zeros(len(ds.timestamps), bool)
    mask[max(0, idx[0] - pad_days):idx[-1] + 1 + pad_days] = True
    return mask


def removed_stats(ds, keep, method, season):
    removed = [c for c in ds.chains if c not in keep]
    if not removed:
        return {}
    pred = predict_profiles(ds, keep, removed, method)
    out = {}
    for c in removed:
        a = np.abs(pred[c] - ds.temps[c])[ds.depths[c] >= PILE_ZONE_M]
        out[c] = {"year_max": float(np.nanmax(a)), "season_max": float(np.nanmax(a[:, season])),
                  "P95": float(np.nanpercentile(a, 95)), "MAE": float(np.nanmean(a))}
    return out


def set_error(st, key):
    return max(v[key] for v in st.values()) if st else 0.0


def greedy(ds, method, objective, mandatory, season):
    keep = list(ds.chains)
    path = [{"n": len(keep), "removed": None, "keep": list(keep),
             "E": {k: 0.0 for k in (*CRITERIA, "MAE")}, "per_chain": {}}]
    while len(keep) > max(3, len(mandatory)):
        best = None
        for c in keep:
            if c in mandatory:
                continue
            trial = [x for x in keep if x != c]
            st = removed_stats(ds, trial, method, season)
            score = (set_error(st, objective), np.mean([v["MAE"] for v in st.values()]))
            if best is None or score < best[0]:
                best = (score, c, st)
        if best is None:
            break
        _, c, st = best
        keep.remove(c)
        E = {k: set_error(st, k) for k in (*CRITERIA, "MAE")}
        path.append({"n": len(keep), "removed": c, "keep": list(keep), "E": E, "per_chain": st})
        print(f"  {method}/{objective}: n={len(keep):2d} drop {c:5s} "
              + " ".join(f"{k}={v:.2f}" for k, v in E.items()), flush=True)
    return path


def n_min(path, key, thr=THRESHOLD_C):
    """Smallest n on the greedy path that still meets the criterion (paths can be non-monotonic)."""
    ok = [p for p in path if p["E"][key] <= thr]
    best = min(ok, key=lambda p: p["n"])
    return {"n": best["n"], "keep": best["keep"], "E": best["E"]}


def run(key, variant, method, pad_days=0):
    ds = datasets()[key]
    mandatory = VARIANTS[key][variant]
    season = thaw_season(ds, pad_days)
    ts = np.array(ds.timestamps)[season]
    print(key, variant, method, "season", ts[0], ts[-1], season.sum(), flush=True)
    res = {"dataset": key, "variant": variant, "method": method, "mandatory": mandatory,
           "chains": ds.chains, "season": [ts[0], ts[-1], int(season.sum())], "paths": {}, "n_min": {}}
    for objective in CRITERIA:
        path = greedy(ds, method, objective, mandatory, season)
        res["paths"][objective] = path
        res["n_min"][objective] = n_min(path, objective)
    suffix = f"-pad{pad_days}" if pad_days else ""
    with open(RESULTS / f"elim-mandatory-{key}-{variant}-{method}{suffix}.pkl", "wb") as f:
        pickle.dump(res, f)
    print(json.dumps({k: v["n"] for k, v in res["n_min"].items()}), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:4], *(int(a) for a in sys.argv[4:5]))
