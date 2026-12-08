"""LOO sweep of the shape parameter ε for the article's RBF kernels, pure sum (degree -1) and with a constant (degree 0).

Output: results/eps-sweep.json and media/interpolation/eps-sweep.png.
"""

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import methods
from common import MEDIA, RESULTS, datasets

warnings.filterwarnings("ignore")

KERNELS = {"multiquadric": "мультиквадратичная", "gaussian": "Гаусса", "inverse_quadratic": "обратная квадратичная",
           "inverse_multiquadric": "обратная мультиквадратичная"}
EPS = [0.02, 0.05, 0.1, 0.2, 0.375, 0.75, 1.5]


def loo_mae(ds, kernel, eps, degree):
    key = f"_sweep_{kernel}_{eps}_{degree}"
    methods.METHODS[key] = (key, lambda xy, v, t: methods.rbf(xy, v, t, kernel, eps, degree))
    errs = []
    for c in ds.chains:
        pred = methods.predict_profiles(ds, [x for x in ds.chains if x != c], [c], key)[c]
        e = np.abs(pred - ds.temps[c])[ds.depths[c] >= 1.0]
        errs.append(e[~np.isnan(e)])
    del methods.METHODS[key]
    e = np.concatenate(errs)
    return float(e.mean()), float(np.percentile(e, 95))


def main():
    dsets = datasets()
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (key, ds) in zip(axs, dsets.items()):
        res[key] = {}
        for i, (k, name) in enumerate(KERNELS.items()):
            for degree, ls in [(-1, "-"), (0, "--")]:
                vals = [loo_mae(ds, k, e, degree) for e in EPS]
                res[key][f"{k}/{degree}"] = dict(zip(map(str, EPS), vals))
                ax.plot(EPS, [v[0] for v in vals], ls, marker="o", ms=3, color=f"C{i}",
                        label=f"{name}, {'без полинома' if degree < 0 else '+ константа'}")
                print(key, k, degree, [round(v[0], 3) for v in vals], flush=True)
        ax.axvline(0.375, color="k", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_ylim(0.3, 1.2)
        ax.set_xlabel("ε, 1/м")
        ax.set_title(ds.name, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("MAE в LOO, °C (глубины ≥ 1 м)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / "eps-sweep.png", dpi=110)
    (RESULTS / "eps-sweep.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
