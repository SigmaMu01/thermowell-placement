"""Validate the warm-anomaly detector on Zoi 68 (known answer: 45-3 at the utility entry) and relate the school's
cold-season anomalies to the orange lines of building-2-scheme.jpg."""

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from PIL import Image

from anomaly import AnomalyParams, cold_season, permutation_test, residuals, score_chains
from common import MEDIA, RESULTS, datasets
from school_lines import SCHEME, load_lines

# zoi-68-scheme.jpg: building frame x 170–1820 px, y 205–887 px = 42 × 17.32 m; pipe entry (yellow circles) at (668.5, 779.8) px
ZOI_PIPE_M = np.array([(668.5 - 170) / 1650 * 42.0, (779.8 - 205) / 682 * 17.32])

GRID = {"daily_thr_c": (0.25, 0.5, 1.0), "min_score_c": (0.75, 1.0, 1.25), "min_z": (2.0, 2.5, 3.0),
        "min_persistence": (0.3, 0.5, 0.7)}


def dist_to(ds, pts):
    return np.array([np.min(np.linalg.norm(pts - p, axis=1)) for p in ds.xy])


def sensitivity(res, reference):
    out = []
    for vals in itertools.product(*GRID.values()):
        p = AnomalyParams(reference=reference, **dict(zip(GRID, vals)))
        t = score_chains(res, p)
        out.append(sorted(c for c, v in t.items() if v["flagged"]))
    return out


def study():
    dsets = datasets()
    lines, meta = load_lines()
    out = {"cold_season": {}, "params": AnomalyParams().__dict__, "grid": {k: list(v) for k, v in GRID.items()}}
    series = {}
    for key, ds in dsets.items():
        season = cold_season(ds)
        out["cold_season"][key] = int(season.sum())
        target = ZOI_PIPE_M[None] if key == "zoi" else lines
        dist = dist_to(ds, target)
        out[key] = {"distance_m": dict(zip(ds.chains, dist.round(2).tolist()))}
        for ref in ("neighbors", "median"):
            p = AnomalyParams(reference=ref)
            res = residuals(ds, p, season)
            t = score_chains(res, p)
            scores = np.array([t[c]["score_c"] for c in ds.chains])
            rho, pval = permutation_test(dist, scores)
            sens = sensitivity(res, ref)
            uniq = {}
            for s in sens:
                uniq[", ".join(s) or "—"] = uniq.get(", ".join(s) or "—", 0) + 1
            out[key][ref] = {"table": t, "flagged": sorted(c for c, v in t.items() if v["flagged"]),
                             "spearman_vs_distance": round(rho, 3), "perm_p": round(pval, 4),
                             "grid_outcomes": dict(sorted(uniq.items(), key=lambda kv: -kv[1]))}
            # without the single strongest chain, to see whether one point drives the correlation
            top = int(np.argmax(scores))
            keep = np.arange(len(scores)) != top
            rho2, p2 = permutation_test(dist[keep], scores[keep])
            out[key][ref]["without_top"] = {"chain": ds.chains[top], "spearman": round(rho2, 3), "perm_p": round(p2, 4)}
            series[key, ref] = res
    (RESULTS / "anomaly.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return dsets, lines, meta, out, series


def _chain_map(ax, ds, table, title, vmax=1.5):
    poly = np.vstack([ds.outline, ds.outline[:1]])
    ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1)
    sc = np.array([table[c]["score_c"] for c in ds.chains])
    pts = ax.scatter(ds.xy[:, 0], ds.xy[:, 1], c=sc, cmap="coolwarm", vmin=-vmax, vmax=vmax, s=170, edgecolors="k", zorder=3)
    for c, (x, y) in zip(ds.chains, ds.xy):
        v = table[c]
        if v["flagged"]:
            ax.scatter([x], [y], s=520, facecolors="none", edgecolors="k", linewidths=2, zorder=4)
        ax.annotate(f"{c}\n{v['score_c']:+.2f}", (x, y), xytext=(0, 11), textcoords="offset points", ha="center",
                    fontsize=7, zorder=5)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    return pts


def plot_zoi(ds, out, series):
    t = out["zoi"]["neighbors"]["table"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    pts = _chain_map(axs[0], ds, t, "Зои 68: остаток косы относительно соседей, холодный сезон, 0.5–3 м (°C, медиана)")
    axs[0].plot(*ZOI_PIPE_M, marker="o", ms=11, mfc="gold", mec="r", mew=2, ls="", label="ввод труб (схема)", zorder=6)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.colorbar(pts, ax=axs[0], shrink=0.8, label="°C")
    res = series["zoi", "neighbors"]
    dates = np.array(ds.timestamps, dtype="datetime64[D]")[cold_season(ds)]
    order = sorted(res, key=lambda c: -t[c]["score_c"])
    for c in order[:4]:
        r = res[c].copy()
        r[1:][np.diff(dates) > np.timedelta64(1, "D")] = np.nan
        axs[1].plot(dates, r, lw=1.6 if c == "45-3" else 0.8, label=f"{c} ({t[c]['score_c']:+.2f})")
    axs[1].axhline(AnomalyParams().daily_thr_c, color="k", ls="--", lw=0.8)
    axs[1].set_xlabel("дни холодного сезона (медиана T на 1 м ≤ −1 °C)")
    axs[1].set_ylabel("остаток, °C")
    axs[1].set_title("Четыре самые тёплые косы: ряд остатка; пунктир — суточный порог", fontsize=10)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / "anomaly-zoi-validation.png", dpi=110)


def plot_school(ds, lines, meta, out):
    t = out["school"]["neighbors"]["table"]
    fig, axs = plt.subplots(1, 2, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1.9, 1]})
    ax = axs[0]
    im = Image.open(SCHEME).convert("L")
    M = np.array(meta["affine_img_to_m"])
    aff = mtransforms.Affine2D(np.array([[M[0, 0], M[1, 0], M[2, 0]], [M[0, 1], M[1, 1], M[2, 1]], [0, 0, 1]]))
    ax.imshow(np.array(im), cmap="gray", alpha=0.35, transform=aff + ax.transData, zorder=0)
    ax.scatter(lines[:, 0], lines[:, 1], s=0.6, color="darkorange", zorder=1, label="оранжевые линии (оцифровано)")
    pts = _chain_map(ax, ds, t, "Школа: тёплые аномалии холодного сезона (остаток к соседям, 0.5–3 м) и оранжевые линии")
    ax.set_xlim(-1, 59)
    ax.set_ylim(19.5, -1)
    ax.legend(loc="lower left", fontsize=8, markerscale=12)
    fig.colorbar(pts, ax=ax, shrink=0.8, label="°C")
    d = out["school"]["distance_m"]
    for ref, mk, col in (("neighbors", "o", "C3"), ("median", "s", "C0")):
        r = out["school"][ref]
        x = [d[c] for c in ds.chains]
        y = [r["table"][c]["score_c"] for c in ds.chains]
        axs[1].scatter(x, y, marker=mk, color=col,
                       label=f"{'к соседям' if ref == 'neighbors' else 'к медиане здания'}: ρ = {r['spearman_vs_distance']:+.2f}, p = {r['perm_p']:.2f}")
        if ref == "neighbors":
            for c, xi, yi in zip(ds.chains, x, y):
                axs[1].annotate(c, (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=7)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_xlabel("расстояние до ближайшей оранжевой линии, м")
    axs[1].set_ylabel("медианный остаток в холодный сезон, °C")
    axs[1].set_title("Связь аномалии с расстоянием (Спирмен, перестановочный тест)", fontsize=10)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(MEDIA / "anomaly-school-map.png", dpi=110)


def main():
    dsets, lines, meta, out, series = study()
    plot_zoi(dsets["zoi"], out, series)
    plot_school(dsets["school"], lines, meta, out)
    for key in ("zoi", "school"):
        for ref in ("neighbors", "median"):
            r = out[key][ref]
            print(key, ref, "flagged", r["flagged"], "rho", r["spearman_vs_distance"], "p", r["perm_p"],
                  "w/o", r["without_top"], "grid", r["grid_outcomes"])


if __name__ == "__main__":
    main()
