"""Figures for docs/placement-optimization.md -> media/placement/*.png."""

import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import ENTRY_ZONE, MEDIA, RESULTS, THRESHOLD
from summarize import CRITERIA, FAMILIES, TAGS, group_of, worst_curves

TITLES = {"zoi": "Зои 68", "school": "Школа (обязательная 52-1)", "school-free": "Школа (без обязательных)"}
STYLE = {"gp_var": ("tab:blue", "-"), "gp_mi": ("tab:cyan", "-"), "kmeans": ("tab:green", "-"),
         "minimax": ("tab:olive", "-"), "lattice": ("tab:gray", "-"), "sa_p95": ("tab:red", "-"),
         "sa_max_season": ("tab:pink", "-"), "existing_p95": ("k", "--"), "existing_max_season": ("0.4", "--"),
         "random": ("tab:brown", ":")}
PLOT_GROUPS = ["dense", "osse-L6", "osse-L12", "osse-L3"]
PLOT_CRIT = ["max_season", "p95", "p95_pooled", "dTstar_over"]
NEW_FAMILIES = ["gp_var", "gp_mi", "kmeans", "minimax", "lattice", "sa_p95", "sa_max_season"]
GEOM_FAMILIES = ["gp_var", "gp_mi", "kmeans", "minimax", "lattice"]


def load(tag):
    p = RESULTS / f"placement-{tag}.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else None


def curves_figure(tag, d, curves):
    n_ex = len(d["chains"])
    fig, axes = plt.subplots(len(PLOT_GROUPS), len(PLOT_CRIT), figsize=(17, 3.1 * len(PLOT_GROUPS)), sharex=True)
    for i, g in enumerate(PLOT_GROUPS):
        for j, c in enumerate(PLOT_CRIT):
            ax = axes[i, j]
            for f in FAMILIES:
                cv = curves.get((f, g, c))
                if not cv:
                    continue
                col, ls = STYLE[f]
                ax.plot(list(cv), list(cv.values()), ls, color=col, lw=1.3, label=FAMILIES[f])
            ex = curves.get(("existing_all", g, c), {}).get(n_ex)
            if ex is not None:
                ax.plot([n_ex], [ex], "k*", ms=12, label="существующая сетка")
            ax.axhline(THRESHOLD, color="r", lw=0.8)
            ax.set_yscale("log")
            ax.grid(alpha=0.3, which="both")
            if i == 0:
                ax.set_title(CRITERIA[c], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{g}\n°C (худший случай)", fontsize=8)
            if i == len(PLOT_GROUPS) - 1:
                ax.set_xlabel("число кос N")
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle(f"{TITLES[tag]}: ошибка от числа кос по критериям и эталонам (сваи вне 4-м зоны источника)", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"curves-{tag}.png", dpi=110)
    plt.close(fig)


def required(cv, ex):
    """N needed: first N meeting the threshold, else first N not worse than the existing grid."""
    nm = min([n for n, v in cv.items() if v <= THRESHOLD], default=None)
    if nm is not None:
        return nm, "порог"
    iso = min([n for n, v in cv.items() if ex is not None and v <= ex], default=None)
    return iso, "как у сетки"


def savings_table(d, curves, crit=("max_year", "max_season", "p95", "p95_pooled", "dTstar_over"),
                  groups=("dense", "osse-L6", "osse-L12", "osse-L3", "osse-nopipe")):
    n_ex = len(d["chains"])
    tab = {}
    for g in groups:
        for c in crit:
            ex = curves.get(("existing_all", g, c), {}).get(n_ex)
            row = {"existing_stat": ex, "existing_passes": bool(ex is not None and ex <= THRESHOLD)}
            for label, fams in (("geometry", GEOM_FAMILIES), ("sa", ["sa_p95", "sa_max_season"]),
                                ("existing", ["existing_p95", "existing_max_season"]), ("random", ["random"])):
                best = None
                for f in fams:
                    cv = curves.get((f, g, c))
                    if not cv:
                        continue
                    n, mode = required(cv, ex)
                    if n is not None and (best is None or n < best[0]):
                        best = (n, mode, f)
                row[label] = best
            tab[(g, c)] = row
    return tab


def savings_figure(all_tabs):
    crit = ["max_year", "max_season", "p95", "p95_pooled", "dTstar_over"]
    groups = ["dense", "osse-L6", "osse-L12", "osse-L3", "osse-nopipe"]
    tags = [t for t in TAGS if t in all_tabs]
    fig, axes = plt.subplots(1, len(tags), figsize=(5.4 * len(tags) + 2.5, 5.2), squeeze=False)
    for k, tag in enumerate(tags):
        tab, n_ex = all_tabs[tag]
        M = np.full((len(crit), len(groups)), np.nan)
        txt = [["" for _ in groups] for _ in crit]
        for i, c in enumerate(crit):
            for j, g in enumerate(groups):
                r = tab[(g, c)]
                new = min([x for x in (r["geometry"], r["sa"]) if x], default=None, key=lambda x: x[0])
                old = r["existing"]
                if new:
                    M[i, j] = n_ex - new[0]
                    mark = "" if new[1] == "порог" else "≈"
                    txt[i][j] = f"{mark}{new[0]}\n(было {old[0] if old else '—'})"
                else:
                    txt[i][j] = "нет"
        ax = axes[0, k]
        im = ax.imshow(M, cmap="RdYlGn", vmin=-6, vmax=12)
        for i in range(len(crit)):
            for j in range(len(groups)):
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(groups)), groups, rotation=30, fontsize=8)
        ax.set_yticks(range(len(crit)), [CRITERIA[c] for c in crit] if k == 0 else [""] * len(crit), fontsize=8)
        ax.set_title(f"{TITLES[tag]}: N на новых позициях (из {n_ex})", fontsize=9)
    fig.subplots_adjust(left=0.17, wspace=0.08, bottom=0.2)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="экономия, кос", shrink=0.8)
    fig.text(0.01, 0.01, "Число — минимальное N при новых позициях (лучшее из геометрических и отжига); «≈» — порог 1 °C "
                         "недостижим, N при ошибке не хуже существующей сетки; «было» — лучшее N без смещения "
                         "(выбрасывание существующих кос).", fontsize=7)
    fig.savefig(MEDIA / "savings.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def layouts_figure(tag, d, n_show, families=("existing_all", "gp_var", "kmeans", "minimax", "sa_p95", "existing_p95")):
    pts, piles, outline = d["pts"], d["piles"], d["outline"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.5))
    src = [pts[d["n_cand"] + len(piles) + d["chains"].index(c)] for c in d["sources"]]
    for ax, f in zip(axes.ravel(), families):
        lay = d["layouts"][f].get(len(d["chains"]) if f == "existing_all" else n_show)
        ax.fill(*np.vstack([outline, outline[:1]]).T, color="#f4f1ea", ec="k")
        ax.plot(piles[:, 0], piles[:, 1], "s", ms=2, color="#c44", alpha=0.5)
        for s in src:
            ax.add_patch(plt.Circle(s, ENTRY_ZONE, color="orange", alpha=0.25))
        ax.plot(d["chain_xy"][:, 0], d["chain_xy"][:, 1], "o", mfc="none", mec="0.6", ms=7)
        if lay is not None:
            xy = pts[lay]
            mand = [i for i, p in enumerate(lay) if p >= d["n_cand"] + len(piles)
                    and d["chains"][p - d["n_cand"] - len(piles)] in d["mandatory"]]
            ax.plot(xy[:, 0], xy[:, 1], "o", color="tab:blue", ms=8)
            if mand:
                ax.plot(xy[mand, 0], xy[mand, 1], "o", color="orange", mec="k", ms=10)
            n = len(lay)
        else:
            n = "—"
        ax.set_title(f"{FAMILIES.get(f, 'существующая сетка')}: N = {n}", fontsize=9)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{TITLES[tag]}: конфигурации при N = {n_show} (синие — косы, оранжевые — обязательные, "
                 f"кружки — существующие позиции, оранжевая зона — 4 м вокруг источника, квадраты — сваи)", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"layouts-{tag}.png", dpi=110)
    plt.close(fig)


def overfit_figure(ds):
    """SA is trained on OSSE seed 0 with the frost-maker RBF; compare with geometry-only families off the training set."""
    fig, axes = plt.subplots(1, len(ds), figsize=(6.5 * len(ds), 4.2), squeeze=False)
    for k, (tag, d) in enumerate(ds.items()):
        ax = axes[0, k]
        rows = d["rows"]
        for f, col in (("sa_p95", "tab:red"), ("gp_var", "tab:blue"), ("kmeans", "tab:green")):
            for sel, ls, lab in ((lambda r: r["group"] == "train", "-", "обучение (OSSE seed 0, RBF)"),
                                 (lambda r: r["group"] == "osse" and "L3" not in r["ref"], "--",
                                  "тест: OSSE seed 1, 3 интерполятора"),
                                 (lambda r: r["group"] == "dense", ":", "тест: плотное поле, перекрёстно")):
                acc = {}
                for r in rows:
                    if r["family"] == f and sel(r):
                        acc[r["N"]] = max(acc.get(r["N"], 0), r["p95"])
                if acc:
                    N = sorted(acc)
                    ax.plot(N, [acc[n] for n in N], ls, color=col, label=f"{FAMILIES[f]} — {lab}")
        ax.set_yscale("log")
        ax.axhline(THRESHOLD, color="k", lw=0.8)
        ax.set_title(f"{TITLES[tag]}: P95 худшей сваи, обучение и тест", fontsize=9)
        ax.set_xlabel("число кос N")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(MEDIA / "overfit-check.png", dpi=120)
    plt.close(fig)


def cross_interp_figure(tag, d, crit="p95_pooled", families=("gp_var", "sa_p95", "kmeans")):
    """N needed per (reference, reconstruction interpolator) — stability of the choice across interpolators."""
    refs = sorted({r["ref"] for r in d["rows"] if r["group"] != "train"})
    interps = ["legacy", "imq", "krig"]
    n_ex = len(d["chains"])
    fig, axes = plt.subplots(1, len(families), figsize=(5.2 * len(families), 4.5), squeeze=False)
    for k, f in enumerate(families):
        M = np.full((len(refs), len(interps)), np.nan)
        for i, ref in enumerate(refs):
            for j, m in enumerate(interps):
                cv = {r["N"]: r[crit] for r in d["rows"] if r["family"] == f and r["ref"] == ref and r["interp"] == m}
                ex = next((r[crit] for r in d["rows"] if r["family"] == "existing_all" and r["ref"] == ref
                           and r["interp"] == m), None)
                if cv:
                    n, _ = required(dict(sorted(cv.items())), ex)
                    M[i, j] = n if n is not None else np.nan
        ax = axes[0, k]
        ax.imshow(M, cmap="viridis_r", vmin=3, vmax=n_ex + 4)
        for i in range(len(refs)):
            for j in range(len(interps)):
                ax.text(j, i, "—" if np.isnan(M[i, j]) else int(M[i, j]), ha="center", va="center", color="w", fontsize=8)
        ax.set_xticks(range(len(interps)), interps)
        ax.set_yticks(range(len(refs)), refs, fontsize=7)
        ax.set_title(f"{FAMILIES[f]}", fontsize=9)
    fig.suptitle(f"{TITLES[tag]}: нужное N по эталону × интерполятору восстановления ({CRITERIA[crit]}; "
                 f"порог или уровень существующей сетки)", fontsize=9)
    fig.tight_layout()
    fig.savefig(MEDIA / f"cross-interp-{tag}.png", dpi=110)
    plt.close(fig)


def real_figure(ds):
    fig, axes = plt.subplots(1, len(ds), figsize=(6.3 * len(ds), 4), squeeze=False)
    for k, (tag, d) in enumerate(ds.items()):
        ax = axes[0, k]
        real = {}
        for r in d["real"]:
            real.setdefault(r["family"], {}).setdefault(r["N"], []).append(r["p95"])
        rnd = real.get("random_existing", {})
        N = sorted(rnd)
        ax.fill_between(N, [np.percentile(rnd[n], 10) for n in N], [np.percentile(rnd[n], 90) for n in N],
                        color="tab:brown", alpha=0.2, label="случайные подмножества, 10–90 %")
        ax.plot(N, [np.median(rnd[n]) for n in N], ":", color="tab:brown", label="случайные, медиана")
        for f, col, lab in (("gp_var_existing", "tab:blue", "ГП-дисперсия (только геометрия и L)"),
                            ("existing_p95", "k", "выбрасывание по OSSE (P95)"),
                            ("existing_max_season", "0.5", "выбрасывание по OSSE (сезонный максимум)")):
            if f in real:
                NN = sorted(real[f])
                ax.plot(NN, [np.median(real[f][n]) for n in NN], "o-", ms=3, color=col, label=lab)
        ax.axhline(THRESHOLD, color="r", lw=0.8)
        ax.set_title(f"{TITLES[tag]}: реальные данные, P95 худшей из убранных кос", fontsize=9)
        ax.set_xlabel("оставлено кос N")
        ax.set_ylabel("°C")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(MEDIA / "real-holdout.png", dpi=120)
    plt.close(fig)


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    ds = {t: load(t) for t in TAGS}
    ds = {t: d for t, d in ds.items() if d is not None}
    tabs = {}
    for tag, d in ds.items():
        curves = worst_curves(d["rows"])
        curves_figure(tag, d, curves)
        tab = savings_table(d, curves)
        tabs[tag] = (tab, len(d["chains"]))
        r = tab[("osse-L6", "p95_pooled")]
        new = min([x for x in (r["geometry"], r["sa"]) if x], default=None, key=lambda x: x[0])
        layouts_figure(tag, d, new[0] if new else len(d["chains"]) // 2)
        cross_interp_figure(tag, d)
    savings_figure(tabs)
    overfit_figure(ds)
    real_figure(ds)
    ser = {tag: {f"{g}|{c}": v for (g, c), v in tab.items()} for tag, (tab, _) in tabs.items()}
    json.dump(ser, open(RESULTS / "savings.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
