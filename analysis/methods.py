"""Spatial interpolators (per depth level, all time slices at once) and the layered + PCHIP pipeline.

Each method maps training points (k, 2) in metres with values (k, T) to predictions at targets (m, 2) -> (m, T).
Time slices sharing the same set of valid training points are solved together.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.optimize import curve_fit

from common import PX_PER_M


def _groups(vals):
    """Yield (row_mask, time_idx) for time slices with an identical missing-value pattern."""
    ok = ~np.isnan(vals)
    keys, inv = np.unique(ok.T, axis=0, return_inverse=True)
    for g, key in enumerate(keys):
        yield key, np.where(inv.ravel() == g)[0]


def _apply(fit_predict, xy, vals, targets, min_points=3):
    out = np.full((len(targets), vals.shape[1]), np.nan)
    for rows, tidx in _groups(vals):
        if rows.sum() < min_points:
            continue
        out[:, tidx] = fit_predict(xy[rows], vals[rows][:, tidx], targets, vals[rows])
    return out


def legacy_rbf(xy, vals, targets):
    """frost-maker: scipy multiquadric, epsilon=100, coordinates in SVG pixels (default linear polynomial)."""
    def fp(p, v, t, _):
        return RBFInterpolator(p * PX_PER_M, v, kernel="multiquadric", epsilon=100.0)(t * PX_PER_M)
    return _apply(fp, xy, vals, targets)


def rbf(xy, vals, targets, kernel, epsilon=1.0, degree=-1):
    """RBF as in Shamugia & Filimonov (2024), eq. (5): T(X) = Σ w_i φ(εr), coordinates in metres.

    degree=-1 is the article's pure sum; degree=0 adds a constant, so decaying kernels relax to the mean
    instead of 0 °C far from the chains.
    """
    def fp(p, v, t, _):
        return RBFInterpolator(p, v, kernel=kernel, epsilon=epsilon, degree=degree)(t)
    return _apply(fp, xy, vals, targets)


def tps(xy, vals, targets):
    def fp(p, v, t, _):
        return RBFInterpolator(p, v, kernel="thin_plate_spline")(t)
    return _apply(fp, xy, vals, targets)


def tin(xy, vals, targets):
    """Delaunay triangulation, linear in barycentric coordinates, IDW p=2 outside the hull (as in the article)."""
    from scipy.interpolate import LinearNDInterpolator

    def fp(p, v, t, _):
        out = LinearNDInterpolator(p, v)(t)
        miss = np.isnan(out[:, 0])
        if miss.any():
            d = np.linalg.norm(t[miss][:, None] - p[None], axis=2)
            w = 1.0 / np.maximum(d, 1e-6) ** 2
            out[miss] = (w / w.sum(1, keepdims=True)) @ v
        return out
    return _apply(fp, xy, vals, targets)


def idw(xy, vals, targets, power=2.0):
    def fp(p, v, t, _):
        d = np.linalg.norm(t[:, None] - p[None], axis=2)
        w = 1.0 / np.maximum(d, 1e-6) ** power
        return (w / w.sum(1, keepdims=True)) @ v
    return _apply(fp, xy, vals, targets)


def nearest(xy, vals, targets):
    def fp(p, v, t, _):
        d = np.linalg.norm(t[:, None] - p[None], axis=2)
        return v[np.argmin(d, axis=1)]
    return _apply(fp, xy, vals, targets, min_points=1)


def building_mean(xy, vals, targets):
    def fp(p, v, t, _):
        return np.repeat(v.mean(0, keepdims=True), len(t), axis=0)
    return _apply(fp, xy, vals, targets, min_points=1)


def _exp_variogram(h, nugget, sill, rng):
    return nugget + sill * (1.0 - np.exp(-h / rng))


def fit_variogram(xy, vals_all):
    """Exponential variogram fitted to time-pooled semivariances of all chain pairs at one depth."""
    k = len(xy)
    h, g = [], []
    for i in range(k):
        for j in range(i + 1, k):
            d = vals_all[i] - vals_all[j]
            d = d[~np.isnan(d)]
            if len(d) > 5:
                h.append(np.linalg.norm(xy[i] - xy[j]))
                g.append(0.5 * np.mean(d ** 2))
    h, g = np.array(h), np.array(g)
    if len(h) < 4 or g.max() <= 0:
        return 0.0, max(g.max() if len(g) else 1e-3, 1e-3), 10.0
    try:
        p, _ = curve_fit(_exp_variogram, h, g, p0=[g.min() * 0.5, g.max(), 10.0],
                         bounds=([0, 1e-6, 1.0], [g.max(), 10 * g.max() + 1e-6, 200.0]), maxfev=5000)
        return tuple(p)
    except RuntimeError:
        return 0.0, g.max(), 10.0


def kriging(xy, vals, targets):
    """Ordinary kriging, exponential variogram fitted on the training chains' whole time series (per depth)."""
    def fp(p, v, t, v_all):
        nug, sill, rng = fit_variogram(p, v_all)
        k = len(p)
        dpp = np.linalg.norm(p[:, None] - p[None], axis=2)
        G = _exp_variogram(dpp, nug, sill, rng)
        np.fill_diagonal(G, 0.0)
        A = np.ones((k + 1, k + 1))
        A[:k, :k] = G
        A[k, k] = 0.0
        dtp = np.linalg.norm(t[:, None] - p[None], axis=2)
        b = np.ones((k + 1, len(t)))
        b[:k] = _exp_variogram(dtp, nug, sill, rng).T
        w = np.linalg.solve(A, b)[:k]  # (k, m)
        return w.T @ v
    return _apply(fp, xy, vals, targets)


def ensemble(xy, vals, targets):
    """Own variant: average of kriging and the legacy RBF (different error structures partly cancel)."""
    return 0.5 * (kriging(xy, vals, targets) + legacy_rbf(xy, vals, targets))


ART_EPS = 0.375  # ε recommended in the article for the multiquadric kernel (1/m)
DECAY_EPS = 0.1  # best ε for decaying kernels with a constant term in the LOO sweep (eps_sweep.py)

METHODS = {
    "legacy_rbf": ("RBF frost-maker (мультиквадрик, ε=100 на пиксель)", legacy_rbf),
    "mq_art": ("Статья: мультиквадрик, ε=0.375", lambda a, b, c: rbf(a, b, c, "multiquadric", ART_EPS)),
    "gauss_art": ("Статья: Гаусс, ε=0.375", lambda a, b, c: rbf(a, b, c, "gaussian", ART_EPS)),
    "iq_art": ("Статья: обратная квадратичная, ε=0.375", lambda a, b, c: rbf(a, b, c, "inverse_quadratic", ART_EPS)),
    "imq_art": ("Статья: обратный мультиквадрик, ε=0.375", lambda a, b, c: rbf(a, b, c, "inverse_multiquadric", ART_EPS)),
    "imq_tuned": ("Подобранный: обратный мультиквадрик, ε=0.1",
                  lambda a, b, c: rbf(a, b, c, "inverse_multiquadric", DECAY_EPS)),
    "imq_const": ("Свой: обратный мультиквадрик + константа, ε=0.1",
                  lambda a, b, c: rbf(a, b, c, "inverse_multiquadric", DECAY_EPS, 0)),
    "tps": ("Полигармонический сплайн r² ln r (TPS)", tps),
    "tin": ("Статья: триангуляция Делоне + IDW снаружи", tin),
    "idw2": ("Статья: IDW, p=2", idw),
    "kriging": ("Кригинг (ГП, эксп. ядро, вариограмма по ряду)", kriging),
    "ensemble": ("Свой: среднее кригинга и RBF frost-maker", ensemble),
    "nearest": ("Ближайшая коса", nearest),
    "mean": ("Среднее по зданию", building_mean),
}


def predict_profiles(ds, train, targets, method):
    """Layered pipeline as in build-temperature-field.py: 2D per depth level, then PCHIP in z.

    train, targets: lists of chain ids. Returns {target: (n_target_depths, T) prediction}.
    """
    fn = METHODS[method][1]
    gxy = ds.xy[[ds.chains.index(c) for c in targets]]
    levels = sorted({d for c in train for d in ds.depths[c]})
    layer_vals, layer_depths = [], []
    for d in levels:
        rows = [c for c in train if d in ds.depths[c]]
        if len(rows) < 3:
            continue
        v = np.array([ds.temps[c][list(ds.depths[c]).index(d)] for c in rows])
        p = ds.xy[[ds.chains.index(c) for c in rows]]
        layer_vals.append(fn(p, v, gxy))  # (m, T)
        layer_depths.append(d)
    L = np.array(layer_vals)  # (n_layers, m, T)
    zl = -np.array(layer_depths)
    out = {}
    for j, c in enumerate(targets):
        prof = L[:, j, :]  # (n_layers, T)
        res = np.full((len(ds.depths[c]), prof.shape[1]), np.nan)
        zt = -ds.depths[c]
        for rows, ti in _groups(prof):
            if rows.sum() < 2:
                continue
            f = PchipInterpolator(zl[rows][::-1], prof[rows][:, ti][::-1], axis=0, extrapolate=True)
            res[:, ti] = f(zt)
        out[c] = res
    return out
