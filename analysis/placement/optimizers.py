"""Layout optimizers. A layout is a list of indices into Building.pts; compulsory chains always come first.

Geometry/statistics-only optimizers (no temperatures, portable to a new drawing): GP variance, GP mutual information,
k-means, minimax over piles, regular lattice, random. Criterion-driven: simulated annealing and backward elimination
of the existing chains, both scored on training reference fields only.
"""

import numpy as np

from core import gp_cov


def _cov(b, A, B, spatial):
    return gp_cov(b.pts[A], b.pts[B], spatial["L"], 0.0) * (1 - spatial["nugget"])


def gp_variance_greedy(b, n_max, spatial, candidates=None, jitter=1e-4):
    """Greedy A-optimal design: each step adds the candidate that most reduces the summed GP posterior variance
    at the piles. Returns nested layouts {N: layout}."""
    cand = np.arange(len(b.cand)) if candidates is None else np.asarray(candidates)
    piles = b.i_piles
    S = list(b.i_mandatory)
    out = {len(S): list(S)}
    n_eff = spatial["nugget"] + jitter
    Kcp = _cov(b, cand, piles, spatial)
    Kcc_diag = np.full(len(cand), 1 - spatial["nugget"]) + n_eff
    while len(S) < n_max:
        if S:
            KSS = _cov(b, S, S, spatial) + n_eff * np.eye(len(S))
            KcS = _cov(b, cand, S, spatial)
            KSp = _cov(b, S, piles, spatial)
            Ainv = np.linalg.solve(KSS, np.hstack([KcS.T, KSp]))
            cov_cp = Kcp - KcS @ Ainv[:, len(cand):]
            var_c = Kcc_diag - np.einsum("ij,ji->i", KcS, Ainv[:, :len(cand)])
        else:
            cov_cp, var_c = Kcp, Kcc_diag
        score = (cov_cp ** 2).sum(1) / np.maximum(var_c, 1e-9)
        score[np.isin(cand, S)] = -np.inf
        S.append(int(cand[np.argmax(score)]))
        out[len(S)] = list(S)
    return out


def gp_mutual_information_greedy(b, n_max, spatial, jitter=1e-4):
    """Krause, Singh & Guestrin (2008): add y maximising σ²(y|A) / σ²(y|V \\ A \\ y) over the candidate grid V."""
    cand = np.arange(len(b.cand))
    S = list(b.i_mandatory)
    out = {len(S): list(S)}
    n_eff = spatial["nugget"] + jitter
    Kvv = _cov(b, cand, cand, spatial) + n_eff * np.eye(len(cand))
    chosen = np.zeros(len(cand), bool)
    while len(S) < n_max:
        var_given_A = np.diag(Kvv).copy()
        if S:
            KSS = _cov(b, S, S, spatial) + n_eff * np.eye(len(S))
            KvS = _cov(b, cand, S, spatial)
            var_given_A -= np.einsum("ij,ji->i", KvS, np.linalg.solve(KSS, KvS.T))
        rest = np.where(~chosen)[0]
        Q = np.linalg.inv(Kvv[np.ix_(rest, rest)])
        var_given_rest = np.full(len(cand), np.inf)
        var_given_rest[rest] = 1.0 / np.diag(Q)
        score = var_given_A / var_given_rest
        score[chosen] = -np.inf
        k = int(np.argmax(score))
        chosen[k] = True
        S.append(int(cand[k]))
        out[len(S)] = list(S)
    return out


def _snap(b, xy, taken):
    d = np.linalg.norm(b.cand[:, None] - xy[None], axis=2)
    out = []
    for j in range(len(xy)):
        order = np.argsort(d[:, j])
        k = next(int(i) for i in order if int(i) not in taken and int(i) not in out)
        out.append(k)
    return out


def kmeans_layout(b, n, restarts=8, iters=60, seed=0):
    """Constrained k-means (centroidal Voronoi) over the area inside the perimeter, compulsory centres fixed."""
    rng = np.random.default_rng(seed)
    X = b.cand
    fixed = b.pts[b.i_mandatory]
    k = n - len(fixed)
    best, best_inertia = None, np.inf
    for _ in range(restarts):
        C = X[rng.choice(len(X), k, replace=False)]
        for _ in range(iters):
            allc = np.vstack([fixed, C])
            lab = np.argmin(np.linalg.norm(X[:, None] - allc[None], axis=2), axis=1)
            newC = np.array([X[lab == len(fixed) + j].mean(0) if np.any(lab == len(fixed) + j) else C[j]
                             for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        allc = np.vstack([fixed, C])
        inertia = (np.linalg.norm(X[:, None] - allc[None], axis=2).min(1) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = C, inertia
    return list(b.i_mandatory) + _snap(b, best, set())


def minimax_layout(b, n, sweeps=4):
    """k-centre over the piles: minimise the largest pile-to-nearest-chain distance (farthest-first + local moves)."""
    P = b.piles
    S = list(b.i_mandatory)
    m = len(S)
    while len(S) < n:
        if S:
            d = np.linalg.norm(P[:, None] - b.pts[S][None], axis=2).min(1)
            far = P[np.argmax(d)]
        else:
            far = P[np.argmin(np.linalg.norm(P - P.mean(0), axis=1))]
        S.append(_snap(b, far[None], set(S))[0])

    def cost(layout):
        d = np.linalg.norm(P[:, None] - b.pts[layout][None], axis=2).min(1)
        return d.max() + 1e-3 * d.mean()

    cur = cost(S)
    for _ in range(sweeps):
        improved = False
        for j in range(m, n):
            near = np.where(np.linalg.norm(b.cand - b.pts[S[j]], axis=1) <= 3.0)[0]
            for c in near:
                if c in S:
                    continue
                trial = S[:j] + [int(c)] + S[j + 1:]
                v = cost(trial)
                if v < cur - 1e-9:
                    S, cur, improved = trial, v, True
        if not improved:
            break
    return S


def lattice_layout(b, n):
    """Regular rectangular lattice over the bounding box, cells as square as possible, points inside the perimeter."""
    from core import inside, CAND_MARGIN

    k = n - len(b.i_mandatory)
    lo, hi = b.outline.min(0), b.outline.max(0)
    w, h = hi - lo
    best = None
    for nx in range(1, k + 3):
        for ny in range(1, k + 3):
            xs = lo[0] + (np.arange(nx) + 0.5) * w / nx
            ys = lo[1] + (np.arange(ny) + 0.5) * h / ny
            g = np.array([(x, y) for y in ys for x in xs])
            g = g[inside(g, b.outline, CAND_MARGIN)]
            if len(g) < k:
                continue
            fixed = b.pts[b.i_mandatory] if b.i_mandatory else b.outline.mean(0)[None]
            while len(g) > k:
                g = np.delete(g, np.argmin(np.linalg.norm(g[:, None] - fixed[None], axis=2).min(1)), 0)
            aspect = abs(np.log((w / nx) / (h / ny)))
            surplus = nx * ny - k
            key = (surplus, aspect)
            if best is None or key < best[0]:
                best = (key, g)
    return list(b.i_mandatory) + _snap(b, best[1], set())


def random_layout(b, n, rng):
    return list(b.i_mandatory) + [int(i) for i in rng.choice(len(b.cand), n - len(b.i_mandatory), replace=False)]


def anneal(b, n, objective, init, iters=1500, seed=0, t0=0.3, t1=0.005, r0=8.0, r1=1.5):
    """Simulated annealing over candidate positions: move one free chain to a random candidate within radius r
    (r and temperature decrease geometrically), occasionally jump anywhere; compulsory chains never move."""
    rng = np.random.default_rng(seed)
    m = len(b.i_mandatory)
    cur = list(init)
    jc = objective(cur)
    best, jb = list(cur), jc
    for it in range(iters):
        f = it / max(iters - 1, 1)
        T = t0 * (t1 / t0) ** f
        r = r0 * (r1 / r0) ** f
        j = int(rng.integers(m, n))
        if rng.random() < 0.1:
            c = int(rng.integers(len(b.cand)))
        else:
            near = np.where(np.linalg.norm(b.cand - b.pts[cur[j]], axis=1) <= r)[0]
            c = int(rng.choice(near)) if len(near) else int(rng.integers(len(b.cand)))
        if c in cur:
            continue
        trial = cur[:j] + [c] + cur[j + 1:]
        jt = objective(trial)
        if jt <= jc or rng.random() < np.exp(-(jt - jc) / T):
            cur, jc = trial, jt
            if jc < jb:
                best, jb = list(cur), jc
    return best, jb


def backward_elimination(b, objective, n_min):
    """Existing chains only: repeatedly drop the chain whose removal keeps the objective lowest."""
    keep = list(b.i_mandatory) + [b.i_chain(c) for c in b.chains if c not in b.mandatory]
    out = {len(keep): list(keep)}
    m = len(b.i_mandatory)
    while len(keep) > n_min:
        trials = [(objective(keep[:j] + keep[j + 1:]), j) for j in range(m, len(keep))]
        _, j = min(trials)
        keep = keep[:j] + keep[j + 1:]
        out[len(keep)] = list(keep)
    return out
