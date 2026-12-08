"""Figures for docs/interpolation-comparison.md (PNG in media/interpolation/)."""

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import MEDIA, RESULTS, datasets, thaw_depth
from methods import METHODS

DS_ORDER = ["zoi", "school"]
TITLES = {"zoi": "Зои 68 (20 кос, 15.12.2024–15.12.2025)",
          "school": "Школа, Свердлова 47а (16 кос, тот же период)"}
COLORS = {"legacy_rbf": "C0", "tps": "C1", "idw2": "C2", "kriging": "C3", "ensemble": "C4", "nearest": "C7", "mean": "C5",
          "mq_art": "C6", "imq_tuned": "C8", "imq_const": "C9", "tin": "olive", "gauss_art": "k", "iq_art": "brown", "imq_art": "navy"}


def loo_methods(summary):
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), sharey=True)
    ms = list(METHODS)
    for ax, key in zip(axs, DS_ORDER):
        S = summary["datasets"][key]["methods"]
        x = np.arange(len(ms))
        ax.bar(x - 0.2, [S[m]["pile"]["MAE"] for m in ms], 0.4, label="MAE", color="C0")
        ax.bar(x + 0.2, [S[m]["pile"]["RMSE"] for m in ms], 0.4, label="RMSE", color="C1")
        ax2 = ax.twinx()
        ax2.plot(x, [S[m]["pile"]["P99"] for m in ms], "kD", label="P99 |ΔT|")
        ax2.set_ylim(0, 8)
        ax.set_ylim(0, 1.6)
        for xi, m in zip(x, ms):
            if S[m]["pile"]["RMSE"] > 1.6:
                ax.text(xi, 1.52, f"{S[m]['pile']['MAE']:.1f}/{S[m]['pile']['RMSE']:.1f}", ha="center", fontsize=7, color="C3")
        if key == DS_ORDER[-1]:
            ax2.set_ylabel("P99 |ΔT|, °C")
        ax.set_xticks(x, [m for m in ms], rotation=35, ha="right")
        ax.set_title(TITLES[key], fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("LOO-ошибка, °C (глубины ≥ 1 м)")
    axs[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(MEDIA / "loo-methods.png", dpi=110)


def loo_by_depth(dsets):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, key in zip(axs, DS_ORDER):
        ds = dsets[key]
        store = pickle.load(open(RESULTS / f"loo-{key}.pkl", "rb"))
        depths = [d for d in ds.all_depths() if sum(d in ds.depths[c] for c in ds.chains) >= 8]
        for m in ["legacy_rbf", "mq_art", "imq_tuned", "tps", "tin", "kriging", "mean"]:
            mae = []
            for d in depths:
                e = np.concatenate([store[m]["errs"][c][list(ds.depths[c]).index(d)] for c in ds.chains if d in ds.depths[c]])
                mae.append(np.nanmean(np.abs(e)))
            ax.plot(mae, depths, "-o", ms=3, label=m, color=COLORS[m])
        ax.invert_yaxis()
        ax.set_xlabel("MAE в LOO, °C")
        ax.set_title(TITLES[key], fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Глубина, м")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(MEDIA / "loo-error-by-depth.png", dpi=110)


def chain_map(dsets, summary):
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
    for ax, key in zip(axs, DS_ORDER):
        ds = dsets[key]
        store = pickle.load(open(RESULTS / f"loo-{key}.pkl", "rb"))["legacy_rbf"]["errs"]
        p95 = [np.nanpercentile(np.abs(store[c][ds.depths[c] >= 1]), 95) for c in ds.chains]
        poly = np.vstack([ds.outline, ds.outline[:1]])
        ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1)
        sc = ax.scatter(ds.xy[:, 0], ds.xy[:, 1], c=p95, cmap="RdYlGn_r", vmin=0, vmax=3, s=160, edgecolors="k")
        for c, (x, y), v in zip(ds.chains, ds.xy, p95):
            ax.annotate(f"{c}\n{v:.1f}", (x, y), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=8)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f"{TITLES[key]}: P95 |ΔT| при выбрасывании косы (RBF frost-maker, глубины ≥ 1 м), °C", fontsize=10)
        plt.colorbar(sc, ax=ax, fraction=0.025)
        ax.set_xlabel("x, м")
        ax.set_ylabel("y, м")
    fig.tight_layout()
    fig.savefig(MEDIA / "loo-chain-map.png", dpi=110)


def zero_isotherm(dsets):
    cases = [("zoi", "47-2"), ("zoi", "45-3"), ("school", "50-3"), ("school", "51-4")]
    fig, axs = plt.subplots(2, 2, figsize=(14, 7), sharey=True)
    for ax, (key, c) in zip(axs.ravel(), cases):
        ds = dsets[key]
        store = pickle.load(open(RESULTS / f"loo-{key}.pkl", "rb"))
        obs = ds.temps[c]
        t = np.arange(ds.nt)
        ax.plot(t, thaw_depth(ds.depths[c], obs), "k-", lw=2, label="натура")
        for m in ["legacy_rbf", "imq_tuned", "idw2"]:
            pred = obs + store[m]["errs"][c]
            ax.plot(t, thaw_depth(ds.depths[c], pred), "-", lw=1, color=COLORS[m], label=m)
        ticks = [i for i, s in enumerate(ds.timestamps) if s[8:10] == "15"]
        ax.set_xticks(ticks, [ds.timestamps[i][2:7] for i in ticks], rotation=45, fontsize=8)
        ax.set_title(f"{TITLES[key]}, коса {c}", fontsize=10)
        ax.grid(alpha=0.3)
    axs[0, 0].invert_yaxis()
    axs[0, 0].set_ylabel("Нижняя граница талой зоны, м")
    axs[1, 0].set_ylabel("Нижняя граница талой зоны, м")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / "zero-isotherm.png", dpi=110)


def elimination_curves(el):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, key in zip(axs, DS_ORDER):
        r = el[key]
        path = r["greedy"]["legacy_rbf/P95"]
        n = [p["n"] for p in path]
        for stat, style in [("max", "-o"), ("P99", "-s"), ("P95", "-^")]:
            ax.plot(n, [p["E"][stat] for p in path], style, ms=4, label=f"жадный RBF, {stat}")
        pk = r["greedy"]["imq_tuned/P95"]
        ax.plot([p["n"] for p in pk], [p["E"]["P95"] for p in pk], "--^", ms=3, color="C3", label="жадный IMQ ε=0.1, P95")
        rnd = r["random"]
        ns = sorted({x["n"] for x in rnd})
        # E for a random subset = max over its removed chains; rebuild per subset
        groups = {}
        for x in rnd:
            groups.setdefault(x["n"], []).append(x)
        lo, med, hi = [], [], []
        for k in ns:
            rows = groups[k]
            n_rm = len(r["chains"]) - k
            subs = [rows[i:i + n_rm] for i in range(0, len(rows), n_rm)]
            e = np.array([max(s["P95"] for s in sub) for sub in subs])
            lo.append(np.percentile(e, 10)); med.append(np.median(e)); hi.append(np.percentile(e, 90))
        ax.fill_between(ns, lo, hi, color="grey", alpha=0.25, label="случайные наборы, P95 (10–90 %)")
        ax.plot(ns, med, color="grey", lw=1)
        ax.axhline(1.0, color="r", lw=1, ls=":")
        ax.set_ylim(0, 5)
        ax.set_xlabel("Число оставленных кос N")
        ax.set_title(TITLES[key], fontsize=10)
        ax.grid(alpha=0.3)
        ax.invert_xaxis()
    axs[0].set_ylabel("Худшая выброшенная коса, |ΔT| °C (≥ 1 м)")
    axs[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(MEDIA / "elimination-curves.png", dpi=110)


def error_vs_distance(el):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    bins = np.arange(0, 26, 2.5)
    for ax, key in zip(axs, DS_ORDER):
        rnd = el[key]["random"]
        d = np.array([x["dist"] for x in rnd])
        for stat, col in [("MAE", "C0"), ("P95", "C1"), ("max", "C3")]:
            v = np.array([x[stat] for x in rnd])
            ax.scatter(d, v, s=3, alpha=0.15, color=col)
            idx = np.digitize(d, bins)
            mids = [(bins[i - 1] + bins[i]) / 2 for i in range(1, len(bins)) if np.sum(idx == i) >= 10]
            meds = [np.median(v[idx == i]) for i in range(1, len(bins)) if np.sum(idx == i) >= 10]
            ax.plot(mids, meds, "-o", color=col, lw=2, label=f"{stat}, медиана по корзинам")
        ax.axhline(1.0, color="r", ls=":", lw=1)
        ax.set_ylim(0, 6)
        ax.set_xlabel("Расстояние до ближайшей оставленной косы, м")
        ax.set_title(TITLES[key], fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("|ΔT| в выброшенной косе, °C (≥ 1 м)")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / "error-vs-distance.png", dpi=110)


def minimal_layouts(dsets, el):
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
    for ax, key in zip(axs, DS_ORDER):
        ds = dsets[key]
        path = el[key]["greedy"]["legacy_rbf/P95"]
        ok = [p for p in path if p["E"]["P95"] <= 1.0]
        best = min(ok, key=lambda p: p["n"])
        keep = set(best["keep"])
        poly = np.vstack([ds.outline, ds.outline[:1]])
        ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1)
        for c, (x, y) in zip(ds.chains, ds.xy):
            if c in keep:
                ax.plot(x, y, "o", ms=11, color="C2", mec="k")
            else:
                pc = best["per_chain"][c]
                ax.plot(x, y, "x", ms=10, color="C3", mew=2)
                ax.annotate(f"P95 {pc['P95']:.2f}", (x, y), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=7, color="C3")
            ax.annotate(c, (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(f"{TITLES[key]}: N = {best['n']} из {len(ds.chains)} при P95 ≤ 1 °C (зелёные — оставлены, крестики — убраны)", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / "minimal-layouts.png", dpi=110)


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    dsets = datasets()
    summary = json.loads((RESULTS / "loo-summary.json").read_text())
    el = {k: pickle.load(open(RESULTS / f"elimination-{k}.pkl", "rb")) for k in DS_ORDER}
    loo_methods(summary)
    loo_by_depth(dsets)
    chain_map(dsets, summary)
    zero_isotherm(dsets)
    elimination_curves(el)
    error_vs_distance(el)
    minimal_layouts(dsets, el)
    es = {k: {"n_chains": len(v["chains"]), "n_min": v["n_min"],
              "order": {m: [p["removed"] for p in path[1:]] for m, path in v["greedy"].items()},
              "curve_legacy_P95": [(p["n"], round(p["E"]["max"], 2), round(p["E"]["P99"], 2), round(p["E"]["P95"], 2),
                                    round(p["E"]["MAE"], 3)) for p in v["greedy"]["legacy_rbf/P95"]]}
          for k, v in el.items()}
    (RESULTS / "elimination-summary.json").write_text(json.dumps(es, ensure_ascii=False, indent=1))
    print(json.dumps({k: v["n_min"] for k, v in es.items()}, indent=1))


if __name__ == "__main__":
    main()
