"""Step 3: greedy backward elimination of chains, random-subset baseline and error vs distance to the nearest chain.

For a kept set S every removed chain is predicted from S (layered 2D + PCHIP pipeline).
Per removed chain we take a statistic of |ΔT| over depths >= 1 m and all times, and E(S) is its maximum over
removed chains, i.e. every removed location must be acceptable.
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
STATS = {
    "max": lambda a: np.nanmax(a),
    "P99": lambda a: np.nanpercentile(a, 99),
    "P95": lambda a: np.nanpercentile(a, 95),
    "MAE": lambda a: np.nanmean(a),
}


def removed_stats(ds, keep, method):
    removed = [c for c in ds.chains if c not in keep]
    if not removed:
        return {}
    pred = predict_profiles(ds, keep, removed, method)
    out = {}
    for c in removed:
        a = np.abs(pred[c] - ds.temps[c])[ds.depths[c] >= PILE_ZONE_M]
        out[c] = {k: float(f(a)) for k, f in STATS.items()}
    return out


def set_error(st, key):
    return max(v[key] for v in st.values()) if st else 0.0


def greedy(ds, method, objective):
    keep = list(ds.chains)
    path = [{"n": len(keep), "removed": None, "keep": list(keep), "E": {k: 0.0 for k in STATS}, "per_chain": {}}]
    while len(keep) > 3:
        best = None
        for c in keep:
            trial = [x for x in keep if x != c]
            st = removed_stats(ds, trial, method)
            score = (set_error(st, objective), np.mean([v["MAE"] for v in st.values()]))
            if best is None or score < best[0]:
                best = (score, c, st)
        _, c, st = best
        keep.remove(c)
        path.append({"n": len(keep), "removed": c, "keep": list(keep),
                     "E": {k: set_error(st, k) for k in STATS}, "per_chain": st})
        print(f"  {method}/{objective}: n={len(keep):2d} drop {c:5s} "
              + " ".join(f"{k}={set_error(st, k):.2f}" for k in STATS), flush=True)
    return path


def n_min(path, key, thr=THRESHOLD_C):
    ok = [p["n"] for p in path if p["E"][key] <= thr]
    return min(ok) if ok else None


def random_subsets(ds, method, reps, rng):
    rows = []
    n_all = len(ds.chains)
    for n in range(3, n_all):
        for _ in range(reps):
            keep = list(rng.choice(ds.chains, n, replace=False))
            st = removed_stats(ds, keep, method)
            kxy = ds.xy[[ds.chains.index(c) for c in keep]]
            for c, v in st.items():
                d = float(np.min(np.linalg.norm(kxy - ds.xy[ds.chains.index(c)], axis=1)))
                rows.append({"n": n, "chain": c, "dist": d, **v})
    return rows


def run(keys=None, reps=40):
    dsets = datasets()
    rng = np.random.default_rng(0)
    res = {}
    for key, ds in dsets.items():
        if keys and key not in keys:
            continue
        print(key, flush=True)
        r = {"chains": ds.chains, "greedy": {}, "n_min": {}}
        for method in ("legacy_rbf", "imq_tuned"):
            for objective in ("max", "P95"):
                path = greedy(ds, method, objective)
                r["greedy"][f"{method}/{objective}"] = path
                r["n_min"][f"{method}/{objective}"] = {k: n_min(path, k) for k in ("max", "P99", "P95")}
        r["random"] = random_subsets(ds, "legacy_rbf", reps, rng)
        res[key] = r
        with open(RESULTS / f"elimination-{key}.pkl", "wb") as f:
            pickle.dump(r, f)
    summary = {k: {"n_chains": len(v["chains"]), "n_min": v["n_min"],
                   "order": {m: [p["removed"] for p in path[1:]] for m, path in v["greedy"].items()}}
               for k, v in res.items()}
    path = RESULTS / "elimination-summary.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(summary)
    path.write_text(json.dumps(old, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    run(sys.argv[1:] or None)
