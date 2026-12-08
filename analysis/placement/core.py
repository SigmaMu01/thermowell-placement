"""Core of the placement study: building geometry, complete chain data, reference fields, interpolators as linear
operators, acceptance criteria and the draft bearing-capacity criterion.

Every interpolator used here is linear in the data, so a layout of chains P and targets Q give a weight matrix
W (|Q| x |P|) and the reconstruction of all depths and days is one product W @ values.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.optimize import curve_fit

from common import FM, DATA, STORE, PX_PER_M, load_dataset, point_in_polygon, svg_geometry

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MEDIA = STORE / "reports" / "media" / "placement"

Z = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])  # common depths, m (pile length 10 m)
ZC = Z >= 1.0                                                     # pile zone used by the temperature criteria
DZ_SEG = np.diff(Z)
THRESHOLD = 1.0                                                   # °C, user default
SEASON = ("2025-06-01", "2025-11-15")                             # thaw season in Salekhard (data: mean T at 1 m >= 0 from 10-22.06 to 24.10-10.11)
CAND_STEP = 1.0                                                   # candidate grid step, m
CAND_MARGIN = 0.5                                                 # minimum distance of a new chain from the perimeter, m

BUILDINGS = {
    "zoi": dict(title="Зои Космодемьянской, 68", json=DATA / "zoi-68-full-year.json", svg=FM / "map_building.svg",
                floors=9),
    # floors of the school are unknown: the load model of Building I (Land 2022 range) is used, which is conservative
    "school": dict(title="Школа, Свердлова 47а", json=FM / "monitoring_data_school.json", svg=FM / "map_school.svg",
                   floors=9),
}


# ----------------------------------------------------------------------------------------------- building + data

@dataclass
class Building:
    key: str
    title: str
    outline: np.ndarray
    chains: list
    chain_xy: np.ndarray
    piles: np.ndarray
    V: np.ndarray                 # (n_chains, nz, T) complete temperatures on Z
    filled: np.ndarray            # (n_chains, nz, T) bool, True where V was filled by interpolation
    timestamps: list
    season: np.ndarray            # (T,) bool
    cand: np.ndarray              # (n_cand, 2) candidate positions for new chains
    mandatory: list               # chain ids whose positions are compulsory for the optimizers
    sources: list                 # chains over a local heat source (anomaly.mandatory_chains): OSSE source, entry zone
    floors: int
    extra: dict = field(default_factory=dict)

    @property
    def pts(self):
        """All points with a reference value: candidates, piles, existing chains (in this order)."""
        return np.vstack([self.cand, self.piles, self.chain_xy])

    @property
    def i_piles(self):
        return np.arange(len(self.cand), len(self.cand) + len(self.piles))

    def i_chain(self, c):
        return len(self.cand) + len(self.piles) + self.chains.index(c)

    @property
    def i_chains(self):
        return np.array([self.i_chain(c) for c in self.chains])

    @property
    def i_mandatory(self):
        return [self.i_chain(c) for c in self.mandatory]

    @property
    def i_sources(self):
        return [self.i_chain(c) for c in self.sources]

    @property
    def area(self):
        x, y = self.outline[:, 0], self.outline[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def inside(pts, poly, margin=0.0):
    ok = point_in_polygon(pts, poly)
    if margin > 0:
        a, b = poly, np.roll(poly, -1, axis=0)
        ab = b - a
        t = np.clip(((pts[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12)[None], 0, 1)
        d = np.linalg.norm(pts[:, None] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)
        ok &= d >= margin
    return ok


def candidate_grid(outline, step=CAND_STEP, margin=CAND_MARGIN):
    lo, hi = outline.min(0), outline.max(0)
    xs = np.arange(lo[0] + margin, hi[0] - margin + 1e-9, step)
    ys = np.arange(lo[1] + margin, hi[1] - margin + 1e-9, step)
    g = np.array([(x, y) for y in ys for x in xs])
    return g[inside(g, outline, margin)]


def legacy_weights(P, Q):
    """frost-maker interpolator: multiquadric ε=100 in SVG pixels with a linear polynomial (≈ linear RBF)."""
    return RBFInterpolator(P * PX_PER_M, np.eye(len(P)), kernel="multiquadric", epsilon=100.0)(Q * PX_PER_M)


def complete_chain_matrix(ds):
    """PCHIP in z inside each chain's sensor range; everything else (missing days, depths below the deepest sensor)
    is filled by the legacy spatial interpolation from the chains that have a value, as in build-temperature-field.py."""
    nc, nz, nt = len(ds.chains), len(Z), ds.nt
    V = np.full((nc, nz, nt), np.nan)
    for i, c in enumerate(ds.chains):
        d, a = ds.depths[c], ds.temps[c]
        for t in range(nt):
            ok = ~np.isnan(a[:, t])
            if ok.sum() < 3:
                continue
            dd = d[ok]
            sel = Z <= dd.max() + 0.3
            V[i, sel, t] = PchipInterpolator(-dd[::-1], a[ok, t][::-1], extrapolate=True)(-Z[sel])
    filled = np.isnan(V)
    for k in range(nz):
        M = V[:, k, :]
        ok = ~np.isnan(M)
        keys, inv = np.unique(ok.T, axis=0, return_inverse=True)
        for g, key in enumerate(keys):
            if key.all():
                continue
            tidx = np.where(inv.ravel() == g)[0]
            W = legacy_weights(ds.xy[key], ds.xy[~key])
            M[np.ix_(~key, tidx)] = W @ M[np.ix_(key, tidx)]
    return V, filled


def load_building(key, mandatory="auto"):
    """mandatory="auto": compulsory chains = heat-source chains found by anomaly.mandatory_chains; or an explicit list."""
    from anomaly import mandatory_chains

    cfg = BUILDINGS[key]
    ds = load_dataset(cfg["title"], cfg["json"], cfg["svg"])
    sources = mandatory_chains(ds)
    mandatory = sources if mandatory == "auto" else list(mandatory)
    _, outline, piles = svg_geometry(cfg["svg"])
    if np.allclose(outline[0], outline[-1]):
        outline = outline[:-1]
    V, filled = complete_chain_matrix(ds)
    ts = np.array([t[:10] for t in ds.timestamps])
    season = (ts >= SEASON[0]) & (ts <= SEASON[1])
    return Building(key, cfg["title"], outline, ds.chains, ds.xy, piles, V.astype(np.float32), filled, list(ts),
                    season, candidate_grid(outline), mandatory, sources, cfg["floors"])


# ----------------------------------------------------------------------------------------- spatial statistics

def matern32(r, L):
    """Matérn 3/2 correlation parameterised by the e-folding length L (corr(L) = 1/e)."""
    a = 2.1462 / L  # (1 + a L) exp(-a L) = exp(-1)
    return (1 + a * r) * np.exp(-a * r)


def empirical_variogram(b, exclude=(), depth_mask=ZC):
    """Time- and depth-pooled semivariance of chain pairs, normalised by the spatial variance of each depth/day."""
    keep = [i for i, c in enumerate(b.chains) if c not in exclude]
    V = b.V[keep][:, depth_mask, :].astype(float)
    var = V.var(0, ddof=1)
    var[var < 1e-6] = np.nan
    h, g = [], []
    for ii in range(len(keep)):
        for jj in range(ii + 1, len(keep)):
            h.append(np.linalg.norm(b.chain_xy[keep[ii]] - b.chain_xy[keep[jj]]))
            g.append(np.nanmean(0.5 * (V[ii] - V[jj]) ** 2 / var))
    return np.array(h), np.array(g)


def fit_spatial_model(b, exclude=()):
    """Normalised Matérn-3/2 variogram γ(h) = n + (1 - n)(1 - ρ(h; L)) with sill 1. Returns nugget n and L."""
    h, g = empirical_variogram(b, exclude)
    f = lambda hh, n, L: n + (1 - n) * (1 - matern32(hh, L))
    (n, L), _ = curve_fit(f, h, g, p0=[0.2, 8.0], bounds=([0, 0.5], [0.95, 200]))
    return float(n), float(L), h, g


def season_sigma(b, exclude=()):
    """Spatial standard deviation across chains, (nz, T), excluding local heat-source chains."""
    keep = [i for i, c in enumerate(b.chains) if c not in exclude]
    return b.V[keep].astype(float).std(0, ddof=1)


# ------------------------------------------------------------------------------------------------ interpolators

def gp_cov(A, B, L, nugget=0.0):
    r = np.linalg.norm(A[:, None] - B[None], axis=2)
    K = (1 - nugget) * matern32(r, L)
    if A is B:
        K[np.diag_indices_from(K)] += nugget
    return K


def kriging_weights(P, Q, L, nugget):
    """Ordinary kriging with the fitted Matérn model; exact at the data points."""
    k = len(P)
    C = (1 - nugget) * matern32(np.linalg.norm(P[:, None] - P[None], axis=2), L)
    C[np.diag_indices_from(C)] = 1.0
    A = np.ones((k + 1, k + 1))
    A[:k, :k] = C
    A[k, k] = 0.0
    c = np.ones((k + 1, len(Q)))
    c[:k] = (1 - nugget) * matern32(np.linalg.norm(P[:, None] - Q[None], axis=2), L)
    d0 = np.linalg.norm(P[:, None] - Q[None], axis=2) < 1e-9
    c[:k][d0] = 1.0
    return np.linalg.solve(A, c)[:k].T


def imq_weights(P, Q):
    """Inverse multiquadric, ε = 0.1 1/m, plus a constant (best decaying kernel in the interpolation comparison)."""
    return RBFInterpolator(P, np.eye(len(P)), kernel="inverse_multiquadric", epsilon=0.1, degree=0)(Q)


INTERPS = {"legacy": "RBF frost-maker", "imq": "обратный мультиквадрик + const", "krig": "кригинг"}


def weights(method, P, Q, spatial):
    if method == "legacy":
        return legacy_weights(P, Q)
    if method == "imq":
        return imq_weights(P, Q)
    if method == "krig":
        return kriging_weights(P, Q, spatial["L"], spatial["nugget"])
    raise KeyError(method)


# ------------------------------------------------------------------------------------------- reference fields

def dense_reference(b, method, spatial):
    """Truth at every point = interpolation of all existing chains with the given method."""
    W = weights(method, b.chain_xy, b.pts, spatial)
    return np.einsum("pc,czt->pzt", W, b.V).astype(np.float32)


def osse_reference(b, L, seed, spatial, pipes=True, pipe_radius=2.0, static_share=0.8):
    """Synthetic truth: building-mean seasonal course + spatially correlated anomaly + local heat source at the entry.

    T(x,z,t) = μ(z,t) + σ(z,t)·[a·G0(x) + c·(cos φ_t G1(x) + sin φ_t G2(x))] + A(z,t)·exp(-d²/2r²)
    μ, σ — mean and spread across chains without the entry chain; G — unit Matérn-3/2 fields with length L;
    A — observed anomaly of the entry chain against μ; φ_t — annual phase, so part of the pattern rotates with season.
    """
    keep = [i for i, c in enumerate(b.chains) if c not in b.sources]
    mu = b.V[keep].astype(float).mean(0)
    sig = b.V[keep].astype(float).std(0, ddof=1)
    src = [(b.chain_xy[b.chains.index(c)], b.V[b.chains.index(c)].astype(float) - mu) for c in b.sources]
    return osse_field(b.pts, L, seed, mu, sig, src if pipes else [], pipe_radius, static_share)


def osse_field(pts, L, seed, mu, sig, sources, pipe_radius=2.0, static_share=0.8):
    """Synthetic field at pts from explicit statistics: mu, sig (nz, T); sources — list of (xy, anomaly (nz, T))."""
    rng = np.random.default_rng(seed)
    K = gp_cov(pts, pts, L) + 1e-6 * np.eye(len(pts))
    Lc = np.linalg.cholesky(K)
    G = Lc @ rng.standard_normal((len(pts), 3))
    nt = mu.shape[1]
    phi = 2 * np.pi * np.arange(nt) / 365.0
    c = np.sqrt(1 - static_share ** 2)
    pattern = static_share * G[:, 0][:, None] + c * (np.outer(G[:, 1], np.cos(phi)) + np.outer(G[:, 2], np.sin(phi)))
    T = mu[None] + sig[None] * pattern[:, None, :]
    for xy, A in sources:
        d = np.linalg.norm(pts - np.asarray(xy), axis=1)
        T += A[None] * np.exp(-d ** 2 / (2 * pipe_radius ** 2))[:, None, None]
    return T.astype(np.float32)


# ------------------------------------------------------------------------------------------------- evaluation

def reconstruct(b, truth, layout, method, spatial, targets):
    """layout: indices into b.pts. Returns reconstruction at target indices (n_targets, nz, T)."""
    P = b.pts[layout]
    W = weights(method, P, b.pts[targets], spatial)
    return np.einsum("qp,pzt->qzt", W, truth[layout])


def temperature_stats(err, season):
    """err: (piles, nz, T) at the pile zone depths only. Statistics in °C."""
    a = np.abs(err)
    per_pile_p95 = np.percentile(a.reshape(a.shape[0], -1), 95, axis=1)
    return {
        "max_year": float(a.max()),
        "max_season": float(a[:, :, season].max()),
        "p95": float(per_pile_p95.max()),
        "p95_pooled": float(np.percentile(a, 95)),
        "mae": float(a.mean()),
    }


ENTRY_ZONE = 4.0  # m: piles this close to a heat-source chain are reported apart (the "_all" statistics include them)


def entry_mask(b):
    """True for piles outside the entry zones."""
    if not b.sources:
        return np.ones(len(b.piles), bool)
    d = np.linalg.norm(b.piles[:, None] - b.pts[b.i_sources][None], axis=2).min(1)
    return d > ENTRY_ZONE


def evaluate(b, truth, layout, method, spatial, days=None, bearing=None):
    """Statistics over piles outside the entry zones (plain keys) and over all piles (keys with suffix _all)."""
    tp = b.i_piles
    rec = reconstruct(b, truth, layout, method, spatial, tp)
    ref = truth[tp]
    sl = slice(None) if days is None else days
    season = b.season if days is None else b.season[days]
    err = (rec - ref)[:, ZC][:, :, sl]
    out_mask = entry_mask(b)
    out = temperature_stats(err[out_mask], season)
    out.update({k + "_all": v for k, v in temperature_stats(err, season).items()})
    if bearing is not None:
        d_ref = bearing.critical_warming(ref)
        d_rec = bearing.critical_warming(rec)
        over = d_rec - d_ref
        out.update({"dTstar_over": float(over[out_mask].max()), "dTstar_over_all": float(over.max()),
                    "dTstar_abs_mean": float(np.abs(over).mean())})
    return out


# ------------------------------------------------------------------------------------------ bearing capacity

R_TABLE = np.array([  # T, R (kPa, pile tip), R_af (kPa, shaft) — frost-maker bearing-capacity-manager.ts
    [0.0, 500, 25], [-0.3, 1000, 50], [-0.5, 1550, 80], [-1.0, 1650, 130], [-1.5, 1750, 160], [-2.0, 2000, 200],
    [-2.5, 2100, 230], [-3.0, 2200, 260], [-3.5, 2300, 290], [-4.0, 2500, 330], [-6.0, 3000, 380],
    [-8.0, 3500, 440], [-10.0, 4000, 500]])
GAMMA_T, GAMMA_C = 0.67, 0.9
PILE_SIDE = 0.3
LAND_LOAD = (28.2, 53.8)  # design pile loads, Land 2022 (Building I)


def capacity(T):
    """F (tf) for profiles T (..., nz) on Z: γt·γc·(R(T_tip)·A·0.04 + Σ R_af(T̄_j)·Δz_j·u)/9.8 as in frost-maker."""
    tt = R_TABLE[::-1, 0]
    R = np.interp(T[..., -1], tt, R_TABLE[::-1, 1])
    Tm = 0.5 * (T[..., 1:] + T[..., :-1])
    Raf = np.interp(Tm, tt, R_TABLE[::-1, 2])
    u, A = 4 * PILE_SIDE, PILE_SIDE ** 2
    return GAMMA_T * GAMMA_C * (R * A * 0.04 + (Raf * DZ_SEG).sum(-1) * u) / 9.8


def tributary_areas(piles, outline, step=0.1):
    g = candidate_grid(outline, step, 0.0)
    d = np.linalg.norm(g[:, None] - piles[None], axis=2) if len(g) * len(piles) < 3e7 else None
    nearest = np.argmin(d, axis=1)
    return np.bincount(nearest, minlength=len(piles)) * step * step


class Bearing:
    """Draft criterion: worst-case reconstruction T̂+δ must not overestimate any pile's critical warming ΔT*.

    ΔT*_i — uniform warming at which min over thaw-season days of F_i(T + ΔT) / N_i reaches 1 (bisection).
    The configuration passes if max_i (ΔT*_i(T̂) − ΔT*_i(T)) ≤ δ = 1 °C, which is the same as requiring that in every
    warming scenario every pile with F(T+ΔT) < N is flagged by F(T̂+ΔT+δ) < N.
    """

    def __init__(self, b, q, days):
        self.areas = tributary_areas(b.piles, b.outline)
        # Voronoi areas of clustered piles spread 0.8–9 m², so loads are clipped to the design range of Land 2022
        self.N = np.clip(b.floors * q * self.areas, LAND_LOAD[0] * b.floors / 9, LAND_LOAD[1] * b.floors / 9)
        self.days = days
        self.q = q

    def critical_warming(self, T, lo=-5.0, hi=15.0, iters=14):
        T = T[:, :, self.days].transpose(0, 2, 1)  # (piles, days, nz)
        a = np.full(len(T), lo)
        bnd = np.full(len(T), hi)
        for _ in range(iters):
            m = 0.5 * (a + bnd)
            k = capacity(T + m[:, None, None]).min(1) / self.N
            ok = k >= 1
            a = np.where(ok, m, a)
            bnd = np.where(ok, bnd, m)
        return 0.5 * (a + bnd)

def calibrate_q(b_zoi):
    """Load per floor q (tf/m²) so that 9·q·A_i of Building I has the median of the Land 2022 range."""
    A = tributary_areas(b_zoi.piles, b_zoi.outline)
    return float(np.mean(LAND_LOAD) / (b_zoi.floors * np.median(A))), A
