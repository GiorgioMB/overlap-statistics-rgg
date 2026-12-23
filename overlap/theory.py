"""Closed forms and explicit sums from the paper.  Nothing here is simulated.

d dimension, t edge length, lam expected degree, f = f_d(t).  JL+ and JL- are the Jost-Liu upper and lower bounds and
JLm is their midpoint; JL+ is the hub-depressed index, HPI the hub-promoted index."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import betainc, gamma
from scipy.stats import norm, poisson, qmc, skewnorm

JL = ("JL+", "JLm", "JL-")

# ------------------------------------------------------------------ geometry of the unit ball
omega = lambda d: np.pi ** (d / 2) / gamma(d / 2 + 1)
f_d = lambda d, t: betainc((d + 1) / 2, 0.5, 1 - np.minimum(np.asarray(t, float), 2.0) ** 2 / 4)
kappa = lambda d, t: omega(d - 1) / (6 * (d + 1) * omega(d)) * t * (1 - t * t / 4) ** ((d + 1) / 2)


# ------------------------------------------------------------------ flat means M(lam, f) as Poisson sums (Lemma 3.3)
def _support(mu):
    return np.arange(int(max(0, np.floor(mu - 9 * np.sqrt(mu) - 12))), int(np.ceil(mu + 9 * np.sqrt(mu) + 25)) + 1)


def kink_mean(lam, f):  # J(lam, f)
    u = lam * (1 - f)
    if u <= 0:
        return 0.0
    l = _support(lam * f)
    k = np.arange(_support(u)[-1] + 1)
    G = poisson.cdf(k, u) * poisson.sf(k, u)
    k, G = k[G > 1e-22], G[G > 1e-22]
    s = l[:, None] + k[None, :]
    return float(poisson.pmf(l, lam * f) @ (l * (G / ((s + 1.0) * (s + 2.0))).sum(1)))


inverse_degree = lambda lam: -np.expm1(-lam) / lam
half_sum = lambda lam, f: f * (1 - inverse_degree(lam))


def empty_lune_mean(lam, f):  # mean of the correction e of Lemma 3.2
    u = lam * (1 - f)
    if u > 60:
        return 0.0  # below exp(-60)
    a = 1.0 + _support(lam * f)
    w = poisson.pmf(a - 1, lam * f)
    q = np.arange(int(u + 12 * np.sqrt(u) + 40))
    pq = poisson.pmf(q, u)
    b = a[:, None] + q
    e = 1 / b + np.maximum(0.0, 1 / a[:, None] - q / b)
    return float(w @ e[:, 0] * pq[0] ** 2 + 2 * pq[0] * (w @ (e[:, 1:] @ pq[1:])))


def sorensen_mean(lam, f):
    l = _support(lam * f)
    v = 2 * lam * (1 - f)
    s = _support(v) if v > 0 else np.array([0])
    return float(poisson.pmf(l, lam * f) @ ((2 * l[:, None] / (2.0 + 2 * l[:, None] + s)) @ poisson.pmf(s, v)))


def jaccard_mean(lam, f):
    w = _support(lam * (2 - f))
    return float(f / (2 - f) * (poisson.pmf(w, lam * (2 - f)) @ (w / (w + 2.0))))


MEAN = {
    "JL+": lambda lam, f: half_sum(lam, f) - kink_mean(lam, f),
    "HPI": lambda lam, f: half_sum(lam, f) + kink_mean(lam, f),
    "JL-": lambda lam, f: 3 * half_sum(lam, f)
    - kink_mean(lam, f)
    - 2
    + 4 * inverse_degree(lam)
    - empty_lune_mean(lam, f),
    "Sorensen": sorensen_mean,
    "Jaccard": jaccard_mean,
}
MEAN["JLm"] = lambda lam, f: (MEAN["JL-"](lam, f) + MEAN["JL+"](lam, f)) / 2

_s, _w = leggauss(48)
_s, _w = (_s + 1) / 2, _w / 2
TQ, WQ = _s**3, _w * 3 * _s**2  # quadrature in t, nodes clustered at t = 0


def mean_bar(stat, d, lam):  # E m_lam(T)
    return float((WQ * d * TQ ** (d - 1) * [MEAN[stat](lam, float(f)) for f in f_d(d, TQ)]).sum())


def theta(stat, d, lam):  # the curvature coefficient (2.5), after integration by parts
    m = np.array([MEAN[stat](lam, float(f)) for f in f_d(d, TQ)])
    inner = (WQ * d * TQ ** (d - 1) * m * (1 - (d + 2) / (2 * d) * TQ**2)).sum()
    return float((inner - MEAN[stat](lam, float(f_d(d, 1.0))) / 2) / (2 * (d + 2)))


# ------------------------------------------------------------------ variance constants (Propositions 5.4 and 5.5)
HESSIAN = {  # d_c Phi and (aa, ab, ac, cc) derivatives at (1, 1, f)
    "Sorensen": (lambda f: f, lambda f: 1 + 0 * f, lambda f: (f / 2, f / 2, -0.5 + 0 * f, 0 * f)),
    "Salton": (lambda f: f, lambda f: 1 + 0 * f, lambda f: (3 * f / 4, f / 4, -0.5 + 0 * f, 0 * f)),
    "Jaccard": (
        lambda f: f / (2 - f),
        lambda f: 2 / (2 - f) ** 2,
        lambda f: (2 * f / (2 - f) ** 3, 2 * f / (2 - f) ** 3, -(2 + f) / (2 - f) ** 3, 4 / (2 - f) ** 3),
    ),
}


def kernel(stat, rho, m, seed):  # the second-order kernel h_Phi(z), |z| = rho, for d = 2
    phi, slope, hess = HESSIAN[stat]
    z = np.array([rho, 0.0])
    q = qmc.Sobol(4, scramble=True, seed=seed).random_base2(m)
    disc = lambda u, R: R * np.sqrt(u[:, :1]) * np.c_[np.cos(2 * np.pi * u[:, 1]), np.sin(2 * np.pi * u[:, 1])]
    inside = lambda x: (np.hypot(x[:, 0], x[:, 1]) <= 1).astype(float)
    w = disc(q[:, :2], 1.0)
    f = f_d(2, np.hypot(*w.T))
    near, iw = float(rho <= 1), inside(w - z)
    first = (slope(f) * (near * iw - f / 2 * (near + iw))).mean()
    i = disc(q[:, 2:], 2.0)
    j = i + w
    ai, aj, bi, bj = inside(i), inside(j), inside(i - z), inside(j - z)
    aa, ab, ac, cc = hess(f)
    second = (
        2
        * (
            aa * (ai * bi + aj * bj)
            + ab * (ai * bj + aj * bi)
            + ac * ((ai + aj) * bi * bj + ai * aj * (bi + bj))
            + cc * ai * aj * bi * bj
        ).mean()
    )
    centre = float((WQ * 2 * TQ * phi(f_d(2, TQ))).sum())
    return near * (float(phi(f_d(2, rho))) - centre) + 2 * first + second


def smooth_constant(stat, m=16, replicates=4):  # v_Phi for d = 2: mean and spread over independent scramblings
    x, w = leggauss(16)
    reps = []
    for seed in range(replicates):
        tot = 0.0
        for lo, hi in ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 3)):
            r = lo + (hi - lo) * (x + 1) / 2
            tot += (w * (hi - lo) / 2 * np.array([kernel(stat, p, m, seed) for p in r]) ** 2 * r).sum()
        reps.append(tot)
    return float(np.mean(reps)), float(np.ptp(reps))


def kink_constant(d, m=20, replicates=8):  # sigma_d^2: mean and standard error over independent scramblings
    def ball(p, R):
        g = norm.ppf(np.clip(p[:, 1:], 1e-12, 1 - 1e-12))
        return R * p[:, :1] ** (1 / d) * g / np.linalg.norm(g, axis=1, keepdims=True)

    lens = lambda x: np.where((q := np.linalg.norm(x, axis=1)) < 2, f_d(d, q), 0.0)
    reps = []
    for seed in range(replicates):
        p = qmc.Sobol(3 * (d + 1), scramble=True, seed=seed).random_base2(m)
        u, v, w = ball(p[:, : d + 1], 1.0), ball(p[:, d + 1 : 2 * d + 2], 1.0), ball(p[:, 2 * d + 2 :], 4.0)
        fu, fv = lens(u), lens(v)
        scale = np.sqrt(np.maximum((1 - fu) * (1 - fv), 1e-300))
        s = np.clip((lens(w) - lens(w + v) - lens(u - w) + lens(u - w - v)) / (2 * scale), -1, 1)
        reps.append((fu * fv * scale * (np.sqrt(1 - s * s) + s * np.arcsin(s) - 1)).mean() * 4.0**d / (4 * np.pi))
    return float(np.mean(reps)), float(np.std(reps, ddof=1) / np.sqrt(replicates))


# ------------------------------------------------------------------ law of one edge (Theorem A(ii))
SLOPE = {"JL+": (lambda f: 1.0, -0.5), "Sorensen": (lambda f: 1.0, 0.0)}  # d_c Phi at (1,1,f) and the kink weight


def limit_law(stat, f):
    slope, g = SLOPE[stat][0](f), SLOPE[stat][1]
    sx = slope * np.sqrt(f * (1 - f) * (1 - f / 2))
    b = g * f * np.sqrt(2 * (1 - f))
    return skewnorm(b / sx, 0, np.hypot(sx, b))


def edge_law(stat, lam, f):  # atoms and weights of sqrt(lam) (Phi - f) on a planted edge
    rng = lambda mu: np.arange(int(max(0, mu - 7 * np.sqrt(mu) - 5)), int(mu + 7 * np.sqrt(mu) + 8))
    u = rng(lam * (1 - f))
    pu = poisson.pmf(u, lam * (1 - f))
    a, b, w = 1 + u[:, None], 1 + u[None], pu[:, None] * pu[None]
    for l in rng(lam * f):
        v = l / (l + np.maximum(a, b)) if stat == "JL+" else 2 * l / (2 * l + a + b)
        yield np.sqrt(lam) * (v - f).ravel(), (w * poisson.pmf(l, lam * f)).ravel()


# ------------------------------------------------------------------ mean on an edge with unequal lune means (Proposition S5.1)
def edge_mean(stat, mu0, mu1, mu2):
    l = _support(mu0)
    w = poisson.pmf(l, mu0)
    if stat == "Sorensen":
        s = _support(mu1 + mu2)
        return float(w @ ((2 * l[:, None] / (2.0 + 2 * l[:, None] + s)) @ poisson.pmf(s, mu1 + mu2)))
    k = np.arange(max(_support(mu1)[-1], _support(mu2)[-1]) + 1)
    F1, F2 = poisson.cdf(k, mu1), poisson.cdf(k, mu2)
    s = l[:, None] + k + 1.0
    kink = 0.5 * float(w @ (l * ((F1 * (1 - F2) + F2 * (1 - F1)) / (s * (s + 1))).sum(1)))
    return sum(0.5 * mu0 / (mu0 + m) * (1 - inverse_degree(mu0 + m)) for m in (mu1, mu2)) - kink
