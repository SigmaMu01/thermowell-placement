"""Step 2: leave-one-out over every chain, all methods, three datasets.

Saves per-chain error arrays (results/loo-<dataset>.npz) and summary metrics (results/loo-summary.json).
"""

import json
import pickle
import time

import numpy as np

from common import RESULTS, datasets, thaw_depth
from methods import METHODS, predict_profiles

PILE_ZONE_M = 1.0  # depths >= 1 m: below the surface sensors that follow underfloor air


def chain_errors(ds, c, pred):
    obs = ds.temps[c]
    err = pred - obs
    z0_obs = thaw_depth(ds.depths[c], obs)
    z0_pred = thaw_depth(ds.depths[c], np.where(np.isnan(obs), np.nan, pred))
    return err, z0_obs, z0_pred


def summarize(ds, errs, z0):
    """errs: {chain: (n_depths, T)}; z0: {chain: (obs, pred)}."""
    def stats(mask_fn):
        e = np.concatenate([errs[c][mask_fn(ds.depths[c])].ravel() for c in ds.chains])
        e = e[~np.isnan(e)]
        return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
                "max": float(np.max(np.abs(e))), "P99": float(np.percentile(np.abs(e), 99)), "n": int(e.size)}

    out = {"all": stats(lambda d: np.ones(len(d), bool)),
           "pile": stats(lambda d: d >= PILE_ZONE_M)}
    dz = []
    for c in ds.chains:
        o, p = z0[c]
        m = ~np.isnan(o) & ~np.isnan(p) & ((o > 0) | (p > 0))
        dz.append(np.abs(o[m] - p[m]))
    dz = np.concatenate(dz)
    out["zero_isotherm"] = {"mean_abs_m": float(dz.mean()) if dz.size else None,
                            "P95_m": float(np.percentile(dz, 95)) if dz.size else None,
                            "max_m": float(dz.max()) if dz.size else None,
                            "share_gt_0.5m": float(np.mean(dz > 0.5)) if dz.size else None, "n": int(dz.size)}
    per_chain = {}
    for c in ds.chains:
        e = errs[c][ds.depths[c] >= PILE_ZONE_M]
        per_chain[c] = {"MAE": float(np.nanmean(np.abs(e))), "max": float(np.nanmax(np.abs(e)))}
    out["per_chain_pile"] = per_chain
    return out


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    dsets = datasets()
    summary = {"qc": {k: d.qc for k, d in dsets.items()}, "datasets": {}}
    for key, ds in dsets.items():
        summary["datasets"][key] = {"name": ds.name, "chains": ds.chains, "n_times": ds.nt,
                                    "first": ds.timestamps[0], "last": ds.timestamps[-1], "methods": {}}
        store = {}
        for m in METHODS:
            t0 = time.time()
            errs, z0 = {}, {}
            for c in ds.chains:
                train = [x for x in ds.chains if x != c]
                pred = predict_profiles(ds, train, [c], m)[c]
                e, zo, zp = chain_errors(ds, c, pred)
                errs[c], z0[c] = e, (zo, zp)
            s = summarize(ds, errs, z0)
            s["seconds"] = round(time.time() - t0, 1)
            summary["datasets"][key]["methods"][m] = s
            store[m] = {"errs": errs, "z0": z0}
            print(f"{key:12s} {m:11s} pile MAE {s['pile']['MAE']:.3f} RMSE {s['pile']['RMSE']:.3f} "
                  f"max {s['pile']['max']:.2f} | all max {s['all']['max']:.2f} | z0 {s['zero_isotherm']['mean_abs_m']:.2f} m "
                  f"({s['seconds']} s)", flush=True)
        with open(RESULTS / f"loo-{key}.pkl", "wb") as f:
            pickle.dump(store, f)
    (RESULTS / "loo-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    run()
