"""N_min tables from results/placement-<building>.pkl -> results/placement-summary.json.

N_min of a family for a criterion and a group of test cases is the smallest N whose layout meets the criterion in
every case of the group (worst case). For random layouts the median over repetitions of the worst-case statistic
is used. Savings are counted against the existing number of chains.
"""

import json
import pickle

import numpy as np

from core import RESULTS, THRESHOLD

CRITERIA = {
    "max_year": "строгий максимум за год",
    "max_season": "строгий максимум за сезон протаивания",
    "p95": "P95 по каждой свае (худшая свая)",
    "p95_pooled": "P95 по всем сваям вместе",
    "dTstar_over": "несущая способность: завышение ΔT* ≤ δ",
}
GROUPS = {
    "dense": "плотное поле из всех кос (3 интерполятора, перекрёстно)",
    "osse-L3": "OSSE, L = 3 м (стресс)",
    "osse-L6": "OSSE, L = 6 м",
    "osse-L12": "OSSE, L = 12 м",
    "osse-nopipe": "OSSE, L = 6 м, без источника у ввода",
}
FAMILIES = {
    "gp_var": "ГП: дисперсия (жадно)",
    "gp_mi": "ГП: взаимная информация (жадно)",
    "kmeans": "k-means (центроиды Вороного)",
    "minimax": "минимакс по сваям",
    "lattice": "регулярная решётка",
    "sa_p95": "отжиг по P95",
    "sa_max_season": "отжиг по сезонному максимуму",
    "existing_p95": "существующие косы: выбрасывание по P95",
    "existing_max_season": "существующие косы: выбрасывание по сезонному максимуму",
    "random": "случайно (медиана 10)",
}


TAGS = ("zoi", "school", "school-free")


def group_of(row):
    if row["group"] == "dense":
        return "dense"
    if row["group"] == "train":
        return "train"
    r = row["ref"]
    if "nopipe" in r:
        return "osse-nopipe"
    return "osse-L" + r.split("-L")[1].split("-")[0]


def worst_curves(rows, suffix=""):
    """{(family, group, criterion): {N: worst-case statistic}} (random: median over reps of the worst case)."""
    acc = {}
    for r in rows:
        g = group_of(r)
        for c in CRITERIA:
            k = c + suffix
            if k not in r:
                continue
            key = (r["family"], g, c, r["N"], r["rep"])
            acc[key] = max(acc.get(key, -np.inf), r[k])
    out = {}
    for (f, g, c, n, rep), v in acc.items():
        out.setdefault((f, g, c), {}).setdefault(n, []).append(v)
    return {k: {n: float(np.median(v)) for n, v in sorted(d.items())} for k, d in out.items()}


def n_min(curve, thr=THRESHOLD):
    ok = [n for n, v in curve.items() if v <= thr]
    return min(ok) if ok else None


def summarize(key):
    d = pickle.load(open(RESULTS / f"placement-{key}.pkl", "rb"))
    n_ex = len(d["chains"])
    out = {"n_existing": n_ex, "area_m2": d["area"], "spatial": d["spatial"], "q_tf_m2_floor": d["q"],
           "mandatory": d["mandatory"], "tables": {}}
    for suffix, label in (("", "outside_entry_zone"), ("_all", "all_piles")):
        curves = worst_curves(d["rows"], suffix)
        tab = {}
        for g in GROUPS:
            for c in CRITERIA:
                ex = curves.get(("existing_all", g, c), {}).get(n_ex)
                row = {"existing_stat": ex, "existing_passes": ex is not None and ex <= THRESHOLD}
                for f in FAMILIES:
                    cv = curves.get((f, g, c))
                    if not cv:
                        continue
                    nm = n_min(cv)
                    iso = min([n for n, v in cv.items() if ex is not None and v <= ex], default=None)
                    row[f] = {"n_min": nm, "saving": (n_ex - nm) if nm is not None else None, "n_iso": iso,
                              "curve": cv}
                tab[f"{g}|{c}"] = row
        out["tables"][label] = tab
    real = {}
    for r in d["real"]:
        real.setdefault(r["family"], {}).setdefault(r["N"], []).append(r)
    out["real_holdout"] = {f: {n: {k: float(np.median([x[k] for x in v])) for k in ("p95", "max_season", "mae")}
                               for n, v in sorted(dd.items())} for f, dd in real.items()}
    return out


def main():
    res = {}
    for key in TAGS:
        p = RESULTS / f"placement-{key}.pkl"
        if p.exists():
            res[key] = summarize(key)
    json.dump(res, open(RESULTS / "placement-summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    for key, s in res.items():
        print(f"== {key}: existing {s['n_existing']} chains")
        tab = s["tables"]["outside_entry_zone"]
        for g in GROUPS:
            for c in CRITERIA:
                row = tab[f"{g}|{c}"]
                best = {f: row[f]["n_min"] for f in FAMILIES if f in row}
                ex = row["existing_stat"]
                print(f"{g:12s} {c:12s} existing {ex if ex is None else round(ex, 2)} | " +
                      " ".join(f"{f}={v}" for f, v in best.items()))


if __name__ == "__main__":
    main()
