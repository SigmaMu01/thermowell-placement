"""Portable design of a thermowell layout for a new building from its drawing and averaged data.

Inputs: frost-maker SVG (outline, piles), utility-entry points, a donor building for the seasonal statistics
(mean course μ(z,t), spatial spread σ(z,t), heat-source anomaly) and the correlation length L, threshold τ, criterion.
Steps:
  1. N0 from the rule (rule.py, κ fitted on the donor building);
  2. layouts for N = 3..N0+6: GP-variance greedy with compulsory chains at the entries (geometry and L only),
     minimax over piles as a fallback;
  3. check of every N on an OSSE ensemble (3 seeds × L and 2L) reconstructed by 3 interpolators; the answer is the
     smallest N whose worst case meets the criterion.
Usage:
  python3 design.py --svg map.svg --entries "41.5,13.2" --like zoi --out school-from-zoi [--tau 1] [--criterion p95_pooled]
Writes results/design-<out>.json and media/placement/design-<out>.png.
"""

import argparse
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import (INTERPS, MEDIA, RESULTS, Building, candidate_grid, entry_mask, evaluate, load_building, osse_field,
                  svg_geometry)
from optimizers import gp_variance_greedy, minimax_layout
from rule import building_params, fit_kappa, required_n
from summarize import worst_curves


def make_building(svg, entries, donor):
    _, outline, piles = svg_geometry(svg)
    if np.allclose(outline[0], outline[-1]):
        outline = outline[:-1]
    names = [f"ввод-{i + 1}" for i in range(len(entries))]
    nt = donor.V.shape[2]
    return Building("design", str(svg), outline, names, np.array(entries, float).reshape(-1, 2), piles,
                    np.zeros((len(names), donor.V.shape[1], nt), np.float32), np.zeros((len(names), 1, 1), bool),
                    donor.timestamps, donor.season, candidate_grid(outline), names, names, donor.floors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg", required=True)
    ap.add_argument("--entries", default="", help='"x,y;x,y" in metres, SVG orientation')
    ap.add_argument("--like", default="zoi", help="donor building for statistics and κ")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--criterion", default="p95_pooled", choices=["p95_pooled", "p95", "max_season"])
    ap.add_argument("--L", type=float, default=None, help="correlation length, m (default: donor's)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    donor = load_building(a.like)
    keep = [i for i, c in enumerate(donor.chains) if c not in donor.sources]
    mu = donor.V[keep].astype(float).mean(0)
    sig = donor.V[keep].astype(float).std(0, ddof=1)
    anomalies = [donor.V[donor.chains.index(c)].astype(float) - mu for c in donor.sources]
    entries = [tuple(map(float, p.split(","))) for p in a.entries.split(";") if p.strip()]
    b = make_building(a.svg, entries, donor)

    d_donor, p_donor = building_params(a.like)
    sp = {"L": a.L or p_donor["L"], "nugget": p_donor["nugget"]}
    kappa = fit_kappa(worst_curves(d_donor["rows"]), p_donor, a.criterion)
    p_new = dict(p_donor, area=float(b.area))
    n0 = required_n(p_new, sp["L"], a.criterion, kappa, a.tau) or 3

    src = [(xy, anomalies[i % len(anomalies)]) for i, xy in enumerate(b.chain_xy)] if anomalies else []
    fields = {f"L{Lm:g}-s{s}": osse_field(b.pts, Lm, 5000 + s, mu, sig, src)
              for Lm in (sp["L"], 2 * sp["L"]) for s in range(3)}
    n_hi = n0 + 6
    fams = {"gp_var": gp_variance_greedy(b, n_hi, sp),
            "minimax": {n: minimax_layout(b, n) for n in range(max(3, len(entries) + 1), n_hi + 1)}}
    check = {}
    for f, fam in fams.items():
        for n, lay in sorted(fam.items()):
            if n < 3:
                continue
            worst = max(evaluate(b, T, lay, m, sp)[a.criterion] for T in fields.values() for m in INTERPS)
            check.setdefault(f, {})[n] = worst
    best = None
    for f, cv in check.items():
        n = min([n for n, v in cv.items() if v <= a.tau], default=None)
        if n is not None and (best is None or n < best[0]):
            best = (n, f)
    res = {"svg": a.svg, "donor": a.like, "area_m2": b.area, "L": sp["L"], "nugget": sp["nugget"], "kappa": kappa,
           "criterion": a.criterion, "tau": a.tau, "n_rule": n0, "checked": check,
           "answer": None if best is None else {"N": best[0], "family": best[1],
                                                "xy_m": b.pts[fams[best[1]][best[0]]].round(2).tolist()}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(RESULTS / f"design-{a.out}.json", "w"), ensure_ascii=False, indent=1, default=float)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax.fill(*np.vstack([b.outline, b.outline[:1]]).T, color="#f4f1ea", ec="k")
    ax.plot(b.piles[:, 0], b.piles[:, 1], "s", ms=2, color="#c44", alpha=0.5)
    if best:
        xy = b.pts[fams[best[1]][best[0]]]
        ax.plot(xy[:, 0], xy[:, 1], "o", color="tab:blue", ms=9)
    if len(entries):
        ax.plot(b.chain_xy[:, 0], b.chain_xy[:, 1], "o", color="orange", mec="k", ms=11)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(f"{a.out}: N = {best[0] if best else '—'} ({best[1] if best else ''}), правило дало {n0}", fontsize=9)
    for f, cv in check.items():
        ax2.plot(list(cv), list(cv.values()), "o-", ms=3, label=f)
    ax2.axhline(a.tau, color="r", lw=0.8)
    ax2.set_yscale("log")
    ax2.set_xlabel("N")
    ax2.set_ylabel(f"{a.criterion}, °C (худший случай)")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig.savefig(MEDIA / f"design-{a.out}.png", dpi=110)
    print(json.dumps({k: v for k, v in res.items() if k != "checked"}, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
