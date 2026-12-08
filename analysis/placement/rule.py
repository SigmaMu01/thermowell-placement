"""Empirical rule "number of chains from the area and size of the underfloor" and its transfer test.

Model: a layout of N chains over area A behaves like a square lattice with step s = sqrt(A / N). The kriging
posterior standard deviation of a unit-variance Matérn-3/2 field (length L, nugget n) inside a lattice cell, sd(s/L, n),
times the spatial spread of temperatures σ and one factor κ per criterion gives the error statistic:
    stat(N) ≈ κ · σ · sd(sqrt(A/N) / L)
The nugget is set to 0: the fitted nuggets (0 at Zoi 68, 0.18 at the school) come from unflagged local anomalies and
make the rule non-transferable. The empirical curve is the best geometry-only layout at each N (worst case over the
test fields). κ is fitted on one building and the rule is checked on the other one, where it was not fitted.
Inverting the model gives the required step s* and N = ceil(A / s*²).
"""

import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import MEDIA, RESULTS, THRESHOLD, ZC, load_building, matern32
from summarize import worst_curves

STATS = {"p95_pooled": "mean", "p95": "max", "max_season": "max"}  # which cell statistic of sd drives the criterion
GROUP_L = {"osse-L6": 6.0, "osse-L12": 12.0, "dense": None}       # None: the building's fitted L
GEOM_FAMILIES = ["gp_var", "gp_mi", "kmeans", "minimax", "lattice"]
RULE_NUGGET = 0.0


def lattice_sd(s_over_L, nugget, k=3, m=12):
    """Posterior sd (unit sill) at points of the central cell of a square lattice with step s (in units of L)."""
    g = np.arange(-k, k + 1) * s_over_L
    P = np.array([(x, y) for x in g for y in g])
    u = (np.arange(m) + 0.5) / m * s_over_L
    Q = np.array([(x, y) for x in u for y in u])
    K = (1 - nugget) * matern32(np.linalg.norm(P[:, None] - P[None], axis=2), 1.0) + (nugget + 1e-9) * np.eye(len(P))
    c = (1 - nugget) * matern32(np.linalg.norm(P[:, None] - Q[None], axis=2), 1.0)
    var = 1.0 - np.einsum("pq,pq->q", c, np.linalg.solve(K, c))
    sd = np.sqrt(np.maximum(var, 0))
    return {"mean": float(sd.mean()), "max": float(sd.max())}


def building_params(tag):
    d = pickle.load(open(RESULTS / f"placement-{tag}.pkl", "rb"))
    b = load_building(d["building"], mandatory=d["mandatory"])
    keep = [i for i, c in enumerate(b.chains) if c not in b.sources]
    sig = b.V[keep][:, ZC].astype(float).std(0, ddof=1)
    return d, {"area": float(b.area), "sigma": float(np.sqrt((sig ** 2).mean())), "L": d["spatial"]["L"],
               "nugget": RULE_NUGGET, "nugget_fitted": d["spatial"]["nugget"], "n_existing": len(b.chains)}


def best_curve(curves, g, stat):
    out = {}
    for f in GEOM_FAMILIES:
        for n, v in curves.get((f, g, stat), {}).items():
            out[n] = min(out.get(n, np.inf), v)
    return dict(sorted(out.items()))


def model(N, p, L, stat, kappa):
    return np.array([kappa * p["sigma"] * lattice_sd(np.sqrt(p["area"] / n) / L, p["nugget"])[STATS[stat]] for n in N])


def fit_kappa(curves, p, stat):
    ratios = []
    for g, Lg in GROUP_L.items():
        cv = best_curve(curves, g, stat)
        if not cv:
            continue
        L = Lg or p["L"]
        N = np.array(sorted(cv))
        ratios += list(np.log(np.array([cv[n] for n in N]) / model(N, p, L, stat, 1.0)))
    return float(np.exp(np.median(ratios)))


def required_n(p, L, stat, kappa, thr=THRESHOLD, n_max=200):
    for n in range(3, n_max):
        if model([n], p, L, stat, kappa)[0] <= thr:
            return n
    return None


def step_table(nugget=RULE_NUGGET):
    """Required lattice step s*/L for a target ratio τ/(κσ) — the portable form of the rule."""
    xs = np.linspace(0.1, 3.0, 59)
    return {stat: [(float(x), lattice_sd(x, nugget)[cs]) for x in xs] for stat, cs in STATS.items() if stat != "p95"}


def main():
    tags = {"zoi": "zoi", "school": "school"}
    data = {k: building_params(t) for k, t in tags.items()}
    curves = {k: worst_curves(data[k][0]["rows"]) for k in tags}
    out = {"params": {k: v[1] for k, v in data.items()}, "fit": {}}
    fig, axes = plt.subplots(len(STATS), 2, figsize=(13, 3.6 * len(STATS)), squeeze=False)
    for i, stat in enumerate(STATS):
        for j, (fit_on, test_on) in enumerate((("zoi", "school"), ("school", "zoi"))):
            pf, pt = data[fit_on][1], data[test_on][1]
            kappa = fit_kappa(curves[fit_on], pf, stat)
            rec = {"kappa": kappa, "groups": {}}
            ax = axes[i, j]
            for g, Lg in GROUP_L.items():
                cv = best_curve(curves[test_on], g, stat)
                if not cv:
                    continue
                L = Lg or pt["L"]
                N = np.array(sorted(cv))
                emp = np.array([cv[n] for n in N])
                pred = model(N, pt, L, stat, kappa)
                n_emp = next((int(n) for n, v in zip(N, emp) if v <= THRESHOLD), None)
                n_pred = required_n(pt, L, stat, kappa)
                rec["groups"][g] = {"L": L, "n_min_empirical": n_emp, "n_min_rule": n_pred,
                                    "mean_abs_log_error": float(np.mean(np.abs(np.log(pred / emp))))}
                line = ax.plot(N, emp, "o-", ms=3, label=f"{g}: оптимизатор (L={L:.1f} м)")[0]
                ax.plot(N, pred, "--", color=line.get_color(), label=f"{g}: правило")
            ax.axhline(THRESHOLD, color="k", lw=0.8)
            ax.set_title(f"{stat}: κ подобран на {fit_on}, проверка на {test_on} (κ={kappa:.2f})", fontsize=9)
            ax.set_xlabel("число кос N")
            ax.set_ylabel("°C, худший случай")
            ax.legend(fontsize=6)
            ax.grid(alpha=0.3)
            out["fit"][f"{stat}|{fit_on}->{test_on}"] = rec
    fig.tight_layout()
    MEDIA.mkdir(parents=True, exist_ok=True)
    fig.savefig(MEDIA / "rule-transfer.png", dpi=120)
    out["step_table"] = step_table()
    out["required_step"] = {}
    for stat in ("p95_pooled",):
        kappa = out["fit"][f"{stat}|zoi->school"]["kappa"]
        for k, (_, p) in data.items():
            for L in (p["L"], 6.0, 12.0):
                n = required_n(p, L, stat, kappa)
                out["required_step"][f"{stat}|{k}|L={L:.1f}"] = {"N": n, "step_m": float(np.sqrt(p["area"] / n)) if n else None}
    json.dump(out, open(RESULTS / "rule.json", "w"), ensure_ascii=False, indent=1)
    for k, v in out["fit"].items():
        print(k, round(v["kappa"], 2), {g: (r["n_min_rule"], r["n_min_empirical"], round(r["mean_abs_log_error"], 2))
                                        for g, r in v["groups"].items()})
    print(out["params"])


if __name__ == "__main__":
    main()
