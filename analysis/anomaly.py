"""Cold-season warm-anomaly detector: finds chains that sit over a local heat source (utility entries, pipes).

Residual of a chain = its temperature minus a reference at the same depth and time, averaged over 0.5–3 m:
  reference="neighbors" — the chain predicted from all other chains (leave-one-out, layered RBF + PCHIP);
  reference="median"    — building median at that depth.
A chain is flagged when, over the cold season,
  score  = median residual            >= min_score_c,
  robust z of score among chains      >= min_z,
  share of days with residual > daily_thr_c >= min_persistence.
mandatory_chains(ds) returns the flagged chains, i.e. candidates for mandatory thermowells.
"""

from dataclasses import dataclass

import numpy as np

from methods import predict_profiles

COLD_DEPTH_M = 1.0
COLD_MEDIAN_C = -1.0


@dataclass
class AnomalyParams:
    reference: str = "neighbors"
    method: str = "legacy_rbf"
    zmin: float = 0.5
    zmax: float = 3.0
    daily_thr_c: float = 0.5
    min_score_c: float = 1.0
    min_z: float = 2.5
    min_persistence: float = 0.5


def cold_season(ds, depth=COLD_DEPTH_M, thr=COLD_MEDIAN_C):
    """Days on which the building median at `depth` is <= thr °C (frozen active layer)."""
    t = np.array([ds.temps[c][list(ds.depths[c]).index(depth)] for c in ds.chains if depth in ds.depths[c]])
    return np.nanmedian(t, axis=0) <= thr


def residuals(ds, p=AnomalyParams(), season=None):
    """{chain: residual series over `season` days} averaged over depths zmin..zmax."""
    season = cold_season(ds) if season is None else season
    out = {}
    for c in ds.chains:
        d = ds.depths[c]
        m = (d >= p.zmin) & (d <= p.zmax)
        if p.reference == "neighbors":
            ref = predict_profiles(ds, [x for x in ds.chains if x != c], [c], p.method)[c][m]
        elif p.reference == "median":
            ref = np.array([np.nanmedian([ds.temps[o][list(ds.depths[o]).index(z)] for o in ds.chains
                                          if z in ds.depths[o]], axis=0) for z in d[m]])
        else:
            raise ValueError(p.reference)
        out[c] = np.nanmean(ds.temps[c][m] - ref, axis=0)[season]
    return out


def score_chains(res, p=AnomalyParams()):
    score = {c: float(np.nanmedian(r)) for c, r in res.items()}
    s = np.array(list(score.values()))
    mad = 1.4826 * np.median(np.abs(s - np.median(s))) or 1e-6
    table = {}
    for c, r in res.items():
        ok = ~np.isnan(r)
        persist = float(np.mean(r[ok] > p.daily_thr_c)) if ok.any() else 0.0
        z = (score[c] - np.median(s)) / mad
        table[c] = {"score_c": round(score[c], 3), "robust_z": round(float(z), 2), "persistence": round(persist, 3),
                    "flagged": bool(score[c] >= p.min_score_c and z >= p.min_z and persist >= p.min_persistence)}
    return table


def detect(ds, p=AnomalyParams(), season=None):
    return score_chains(residuals(ds, p, season), p)


def mandatory_chains(ds, p=AnomalyParams(), season=None):
    """Chains that should stay in any reduced layout because they see a local heat source."""
    return sorted(c for c, v in detect(ds, p, season).items() if v["flagged"])


def permutation_test(x, y, n=20000, seed=0):
    """Spearman ρ between x and y with a two-sided permutation p-value (exact enough for 16 points)."""
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n)])
    return float(rho), float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (n + 1))
