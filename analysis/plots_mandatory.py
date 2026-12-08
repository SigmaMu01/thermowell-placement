"""Plots and summary for elimination_mandatory.py: savings per method × criterion, curves and layouts."""

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import MEDIA, RESULTS, datasets
from elimination_mandatory import CRITERIA, METHODS, THRESHOLD_C

MAIN = [("zoi", "pipe"), ("school", "none")]
TITLES = {"zoi": "Зои 68 (обязательна 45-3 у ввода труб)", "school": "Школа (вводов на чертеже нет)"}
CRIT_RU = {"year_max": "строгий max за год", "season_max": "строгий max за сезон протаивания", "P95": "P95 за год"}
METHOD_RU = {"legacy_rbf": "RBF frost-maker", "imq_tuned": "обр. мультиквадрик ε=0.1", "tin": "Делоне + IDW"}


def load(key, variant, method, pad=0):
    suffix = f"-pad{pad}" if pad else ""
    return pickle.load(open(RESULTS / f"elim-mandatory-{key}-{variant}-{method}{suffix}.pkl", "rb"))


def savings_plot(res):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    w = 0.26
    for ax, (key, variant) in zip(axs, MAIN):
        total = len(res[key, variant, METHODS[0]]["chains"])
        for i, m in enumerate(METHODS):
            r = res[key, variant, m]
            saved = [total - r["n_min"][c]["n"] for c in CRITERIA]
            bars = ax.bar(np.arange(3) + (i - 1) * w, saved, w, label=METHOD_RU[m])
            for b, s, c in zip(bars, saved, CRITERIA):
                ax.annotate(f"{s}\n({r['n_min'][c]['n']})", (b.get_x() + w / 2, s), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(3), [CRIT_RU[c] for c in CRITERIA], fontsize=9)
        ax.set_ylabel(f"убрано кос из {total}")
        ax.set_ylim(0, total * 0.7)
        ax.set_title(f"{TITLES[key]}: экономия (в скобках — оставлено)", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(MEDIA / "mandatory-savings.png", dpi=110)


def curves_plot(res):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
    for row, (key, variant) in enumerate(MAIN):
        for col, c in enumerate(CRITERIA):
            ax = axs[row, col]
            for m in METHODS:
                path = res[key, variant, m]["paths"][c]
                n = [p["n"] for p in path]
                e = [p["E"][c] for p in path]
                ax.plot(n, e, "o-", ms=3, label=METHOD_RU[m])
            ax.axhline(THRESHOLD_C, color="k", ls="--", lw=1)
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(0, 20)
            ax.invert_xaxis()
            ax.grid(alpha=0.3)
            ax.set_title(f"{TITLES[key].split(' (')[0]}: {CRIT_RU[c]}", fontsize=10)
            ax.set_xlabel("оставлено кос")
            if col == 0:
                ax.set_ylabel("худшая убранная коса, °C")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Жадное выбрасывание: цель совпадает с критерием; пунктир — порог 1 °C", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / "mandatory-curves.png", dpi=110)


def layouts_plot(res, dsets):
    fig, axs = plt.subplots(2, 2, figsize=(16, 8.5))
    for row, (key, variant) in enumerate(MAIN):
        ds = dsets[key]
        r = res[key, variant, "legacy_rbf"]
        for col, c in enumerate(("season_max", "P95")):
            ax = axs[row, col]
            best = r["n_min"][c]
            keep = set(best["keep"])
            per = next(p for p in r["paths"][c] if p["n"] == best["n"])["per_chain"]
            poly = np.vstack([ds.outline, ds.outline[:1]])
            ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1)
            for ch, (x, y) in zip(ds.chains, ds.xy):
                if ch in r["mandatory"]:
                    ax.plot(x, y, "*", ms=18, color="C1", mec="k")
                elif ch in keep:
                    ax.plot(x, y, "o", ms=10, color="C2", mec="k")
                else:
                    ax.plot(x, y, "x", ms=9, color="C3", mew=2)
                    ax.annotate(f"{per[ch][c]:.2f}", (x, y), xytext=(0, -15), textcoords="offset points",
                                ha="center", fontsize=7, color="C3")
                ax.annotate(ch, (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_title(f"{TITLES[key]}\n{CRIT_RU[c]} ≤ 1 °C, RBF frost-maker: N = {best['n']} из {len(ds.chains)}",
                         fontsize=9)
    fig.text(0.5, 0.005, "звезда — обязательная коса, зелёные — оставлены, крестики — убраны (подпись — ошибка по критерию, °C)",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(MEDIA / "mandatory-layouts.png", dpi=110)


def main():
    dsets = datasets()
    res = {(k, v, m): load(k, v, m) for k, v in [*MAIN, ("zoi", "none"), ("school", "51-4")] for m in METHODS}
    pad = {(k, v, m): load(k, v, m, 15) for k, v in MAIN for m in METHODS}
    savings_plot(res)
    curves_plot(res)
    layouts_plot(res, dsets)
    summary = {}
    for (k, v, m), r in res.items():
        total = len(r["chains"])
        summary.setdefault(k, {}).setdefault(v, {"mandatory": r["mandatory"], "season": r["season"][:2]})[m] = {
            c: {"n_min": r["n_min"][c]["n"], "saved": total - r["n_min"][c]["n"], "keep": sorted(r["n_min"][c]["keep"]),
                "E": {a: round(b, 2) for a, b in r["n_min"][c]["E"].items()}} for c in CRITERIA}
    for (k, v, m), r in pad.items():
        summary[k][v][m]["season_max_pad15"] = {"season": r["season"][:2], "n_min": r["n_min"]["season_max"]["n"]}
    (RESULTS / "elim-mandatory-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
