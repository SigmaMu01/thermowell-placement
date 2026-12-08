"""Placement study for one building: reference fields, layouts from every optimizer, evaluation on held-out cases.

Usage: python3 run.py zoi|school [--free] [--quick]
Writes results/placement-<tag>.pkl and results/run-<tag>.log; tag = building, plus "-free" without compulsory chains.
"""

import pickle
import sys
import time

import numpy as np

from core import (BUILDINGS, INTERPS, RESULTS, ZC, Bearing, calibrate_q, dense_reference, entry_mask, evaluate,
                  fit_spatial_model, load_building, osse_reference, weights)
from optimizers import (anneal, backward_elimination, gp_mutual_information_greedy, gp_variance_greedy,
                        kmeans_layout, lattice_layout, minimax_layout, random_layout)

OSSE_L = (3.0, 6.0, 12.0)
TRAIN_L = (6.0, 12.0)  # L = 3 m is not resolvable by any affordable layout and stays a test-only stress case
TRAIN_SEED, TEST_SEED = 0, 1
EXTRA_N = 4  # geometric families go this many chains beyond the existing count


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def build_references(b, sp):
    refs, cases = {}, []
    for m in INTERPS:
        refs[f"dense-{m}"] = dense_reference(b, m, sp)
    base = 1000 if b.key == "zoi" else 2000
    for L in OSSE_L:
        for s in (TRAIN_SEED, TEST_SEED):
            refs[f"osse-L{L:g}-s{s}"] = osse_reference(b, L, base + 10 * int(L) + s, sp)
    refs["osse-L6-s1-nopipe"] = osse_reference(b, 6.0, base + 61, sp, pipes=False)
    for a in INTERPS:
        for m in INTERPS:
            if m != a:
                cases.append((f"dense-{a}", m, "dense"))
    for r in refs:
        if r.startswith("osse") and f"s{TEST_SEED}" in r:
            for m in INTERPS:
                cases.append((r, m, "osse"))
    train = [(f"osse-L{L:g}-s{TRAIN_SEED}", "legacy", "train") for L in TRAIN_L]
    return refs, cases + train, train


class Objective:
    """Training score: worst over the training OSSE fields of a temperature statistic at piles outside entry zones,
    every third day, reconstruction with the frost-maker RBF."""

    def __init__(self, b, refs, train, sp, stat):
        self.b, self.sp, self.stat = b, sp, stat
        self.days = np.arange(0, b.V.shape[2], 3)
        self.season = b.season[self.days]
        self.tp = b.i_piles[entry_mask(b)]
        self.truth = [refs[r][:, ZC][:, :, self.days] for r, _, _ in train]
        self.cache = {}

    def __call__(self, layout):
        key = tuple(sorted(layout))
        if key in self.cache:
            return self.cache[key]
        W = weights("legacy", self.b.pts[layout], self.b.pts[self.tp], self.sp)
        worst = 0.0
        for T in self.truth:
            e = np.abs(np.einsum("qp,pzt->qzt", W, T[layout]) - T[self.tp])
            if self.stat == "p95":
                v = np.percentile(e.reshape(len(self.tp), -1), 95, axis=1).max()
            else:
                v = e[:, :, self.season].max()
            worst = max(worst, float(v))
        self.cache[key] = worst
        return worst


def real_holdout(b, layout_chains):
    """Real-data check for layouts made of existing chains: measured vs reconstructed at the dropped chains."""
    keep = [b.chains.index(c) for c in layout_chains]
    drop = [i for i in range(len(b.chains)) if i not in keep]
    if not drop:
        return None
    W = weights("legacy", b.chain_xy[keep], b.chain_xy[drop], None)
    rec = np.einsum("qp,pzt->qzt", W, b.V[keep].astype(float))
    obs = b.V[drop].astype(float)
    e = np.abs(rec - obs)
    e[b.filled[drop]] = np.nan
    e = e[:, ZC]
    p95 = np.nanmax([np.nanpercentile(x, 95) for x in e])
    return {"p95": float(p95), "max_season": float(np.nanmax(e[:, :, b.season])), "max_year": float(np.nanmax(e)),
            "mae": float(np.nanmean(e))}


def main(key, quick=False, free=False):
    """free=True: no compulsory chains (heat sources are still simulated and reported apart)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = key + ("-free" if free else "")
    fh = open(RESULTS / f"run-{tag}.log", "w")
    t0 = time.time()
    b = load_building(key, mandatory=[] if free else "auto")
    nug, L, h, g = fit_spatial_model(b, exclude=b.sources)
    sp = {"L": L, "nugget": nug}
    zoi = b if key == "zoi" else load_building("zoi")
    q, _ = calibrate_q(zoi)
    days_b = np.where(b.season)[0][::2]
    bearing = Bearing(b, q, days_b)
    log(f"{tag}: heat-source chains {b.sources}, compulsory {b.mandatory}; area {b.area:.1f} m², {len(b.chains)} chains, {len(b.piles)} piles, {len(b.cand)} candidates; "
        f"Matérn-3/2 L={L:.2f} m nugget={nug:.3f}; q={q:.3f} tf/m²/floor; N {bearing.N.min():.1f}..{bearing.N.max():.1f} tf; "
        f"piles outside entry zone {entry_mask(b).sum()}", fh)

    refs, cases, train = build_references(b, sp)
    n_ex = len(b.chains)
    m = len(b.mandatory)
    n_lo = max(3, m + 2)
    n_hi = n_ex + EXTRA_N
    layouts = {}

    layouts["gp_var"] = {n: l for n, l in gp_variance_greedy(b, n_hi, sp).items() if n >= n_lo}
    layouts["gp_mi"] = {n: l for n, l in gp_mutual_information_greedy(b, n_hi, sp).items() if n >= n_lo}
    layouts["kmeans"] = {n: kmeans_layout(b, n) for n in range(n_lo, n_hi + 1)}
    layouts["minimax"] = {n: minimax_layout(b, n) for n in range(n_lo, n_hi + 1)}
    layouts["lattice"] = {n: lattice_layout(b, n) for n in range(n_lo, n_hi + 1)}
    log(f"geometric layouts done {time.time() - t0:.0f} s", fh)

    objectives = {s: Objective(b, refs, train, sp, s) for s in ("p95", "max_season")}
    sa_iters = 300 if quick else 1500
    for s, obj in objectives.items():
        fam = {}
        for n in range(n_lo, n_ex + 1):
            init = layouts["kmeans"][n]
            best, jb = anneal(b, n, obj, init, iters=sa_iters, seed=n)
            fam[n] = best
            log(f"  SA[{s}] N={n}: train {jb:.2f} (k-means start {obj(init):.2f})", fh)
        layouts[f"sa_{s}"] = fam
        layouts[f"existing_{s}"] = {n: l for n, l in backward_elimination(b, obj, n_lo).items()}
        log(f"SA + elimination [{s}] done {time.time() - t0:.0f} s", fh)

    rng = np.random.default_rng(7)
    reps = 3 if quick else 10
    rand = {(n, r): random_layout(b, n, rng) for n in range(n_lo, n_ex + 1) for r in range(reps)}
    layouts["existing_all"] = {n_ex: list(b.i_chains)}

    rows = []
    jobs = [(f, n, 0, l) for f, fam in layouts.items() for n, l in fam.items()]
    jobs += [("random", n, r, l) for (n, r), l in rand.items()]
    for i, (fam, n, rep, lay) in enumerate(jobs):
        for ref, interp, group in cases:
            st = evaluate(b, refs[ref], lay, interp, sp, bearing=bearing if group != "train" else None)
            rows.append({"family": fam, "N": n, "rep": rep, "ref": ref, "interp": interp, "group": group, **st})
        if i % 25 == 0:
            log(f"  evaluated {i + 1}/{len(jobs)} layouts, {time.time() - t0:.0f} s", fh)

    # real-data hold-out: geometry-only choice among existing positions vs random subsets vs OSSE-trained elimination
    real = []
    gp_exist = gp_variance_greedy(b, n_ex, sp, candidates=b.i_chains)
    inv = {b.i_chain(c): c for c in b.chains}
    for n in range(n_lo, n_ex):
        real.append({"family": "gp_var_existing", "N": n, **real_holdout(b, [inv[i] for i in gp_exist[n]])})
        for s in ("p95", "max_season"):
            real.append({"family": f"existing_{s}", "N": n,
                         **real_holdout(b, [inv[i] for i in layouts[f"existing_{s}"][n]])})
        for r in range(30):
            pick = list(b.mandatory) + list(rng.choice([c for c in b.chains if c not in b.mandatory], n - m,
                                                      replace=False))
            real.append({"family": "random_existing", "N": n, "rep": r, **real_holdout(b, pick)})
    layouts["gp_var_existing"] = {n: l for n, l in gp_exist.items() if n >= n_lo}

    with open(RESULTS / f"placement-{tag}.pkl", "wb") as f:
        pickle.dump({"rows": rows, "real": real, "layouts": layouts, "random": rand, "spatial": sp, "q": q,
                     "loads": bearing.N, "areas": bearing.areas, "variogram": (h, g), "cases": cases,
                     "pts": b.pts, "n_cand": len(b.cand), "piles": b.piles, "outline": b.outline,
                     "chains": b.chains, "chain_xy": b.chain_xy, "mandatory": b.mandatory, "sources": b.sources,
                     "building": key, "tag": tag,
                     "entry_mask": entry_mask(b), "area": b.area}, f)
    log(f"done {time.time() - t0:.0f} s, {len(rows)} evaluations", fh)


if __name__ == "__main__":
    main(sys.argv[1], quick="--quick" in sys.argv, free="--free" in sys.argv)
