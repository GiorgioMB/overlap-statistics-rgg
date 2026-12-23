"""The experiments of Section 7 and of the supplement.  Each function returns a JSON-serialisable result."""

import itertools
from fractions import Fraction
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from . import conformal, lens
from .simulation import VOLUME, centred_averages, unit_signal
from .theory import (
    JL,
    MEAN,
    SLOPE,
    TQ,
    WQ,
    edge_law,
    edge_mean,
    f_d,
    kappa,
    kink_constant,
    limit_law,
    smooth_constant,
    theta,
)


# ------------------------------------------------------------------ deterministic checks
def identity(run, top=40):
    """Lemma 3.2 for all triples of counts up to `top`, in rational arithmetic."""
    n = bad = 0
    for c, p, q in itertools.product(range(top + 1), repeat=3):
        a, b = 1 + c + p, 1 + c + q
        lo, hi = min(a, b), max(a, b)
        x = 1 - Fraction(1, a) - Fraction(1, b)
        lower = -max(x - Fraction(c, lo), 0) - max(x - Fraction(c, hi), 0) + Fraction(c, hi)
        e = 2 * Fraction(c, hi) + Fraction(c, lo) - 2 + Fraction(2, a) + Fraction(2, b) - lower
        n += 1
        bad += not (0 <= e <= Fraction(1, a) + Fraction(1, b) and (e == 0) == (min(p, q) >= 1))
    return {"cases": n, "violations": bad, "top": top}


def _lower(a, b, c):
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    x = 1 - 1 / a - 1 / b
    return -np.maximum(x - c / lo, 0) - np.maximum(x - c / hi, 0) + c / hi


def flat_means(run):
    """Lemma 3.3 against Monte Carlo."""
    rng, N, z = np.random.default_rng(11), 5_000_000 if run.scale == "paper" else 250_000, []
    for lam in (2, 10, 50, 400):
        for d, t in ((2, 0.02), (2, 0.5), (3, 1.0)):
            f = float(f_d(d, t))
            L = rng.poisson(lam * f, N).astype(float)
            a, b = 1 + L + rng.poisson(lam * (1 - f), N), 1 + L + rng.poisson(lam * (1 - f), N)
            v = {
                "JL+": L / np.maximum(a, b),
                "HPI": L / np.minimum(a, b),
                "JL-": _lower(a, b, L),
                "Sorensen": 2 * L / (a + b),
                "Jaccard": L / (a + b - L),
            }
            v["JLm"] = (v["JL-"] + v["JL+"]) / 2
            z += [(x.mean() - MEAN[k](lam, f)) / (x.std() / np.sqrt(N)) for k, x in v.items()]
    return {"comparisons": len(z), "samples": N, "max_abs_z": float(np.abs(z).max())}


def one_edge(run):
    """Theorem A(ii): the law of sqrt(lam)(Phi - phi(t)) on a planted edge, computed, against its limit (d = 2)."""
    dist, curves, edges = [], {}, np.linspace(-3.2, 2.8, 61)
    for stat in SLOPE:
        for lam in (100, 1000):
            for t in (0.25, 0.5, 0.75, 1.0):
                f = float(f_d(2, t))
                law = limit_law(stat, f)
                x, w = map(np.concatenate, zip(*edge_law(stat, lam, f))) if lam < 500 else _binned(stat, lam, f)
                o = np.argsort(x)
                x, w = x[o], w[o]
                c = np.cumsum(w)
                last = np.r_[x[1:] > x[:-1] + 1e-12, True]
                hi = c[last]
                lo = np.r_[0, hi[:-1]]
                F = law.cdf(x[last])
                dist.append(
                    {
                        "stat": stat,
                        "lam": lam,
                        "t": t,
                        "distance": float(max(np.abs(hi - F).max(), np.abs(lo - F).max())),
                    }
                )
                if t == 0.75:
                    curves[f"{stat}_{lam}"] = (np.histogram(x, edges, weights=w)[0] / np.diff(edges)).tolist()
        g = np.linspace(-3.2, 2.8, 241)
        curves[f"{stat}_limit"] = [g.tolist(), limit_law(stat, float(f_d(2, 0.75))).pdf(g).tolist()]
    return {
        "distances": dist,
        "curves": curves,
        "edges": edges.tolist(),
        "max_scaled": max(q["distance"] * np.sqrt(q["lam"]) for q in dist),
    }


def _binned(stat, lam, f, width=2e-4):
    acc = {}
    lo, hi = -12.0, 12.0
    n = int((hi - lo) / width)
    tot = np.zeros(n)
    for x, w in edge_law(stat, lam, f):
        tot += np.bincount(((x - lo) / width).astype(int), weights=w, minlength=n)[:n]
    k = np.nonzero(tot)[0]
    return lo + (k + 0.5) * width, tot[k]


GEOMETRY = {
    "S2": (2, 1.5),
    "H2": (2, -1.5),
    "S3": (3, 3.2),
    "S2xR_S": (3, 1.4),
    "S2xR_R": (3, 0.4),
}  # dimension and rho(v)


def lens_volumes(run):
    """Proposition 4.1 and Corollary 4.2 by quadrature."""
    rows = [
        {
            "geometry": g,
            "t": t,
            "limit": float(kappa(d, t) * rho),
            "values": [(lens.lens_ratio(g, r, t) - float(f_d(d, t))) / r**2 for r in (0.2, 0.1, 0.05)],
        }
        for g, (d, rho) in GEOMETRY.items()
        for t in (0.25, 0.5, 0.75, 1.0)
    ]
    cl = {
        s: [
            (lens.clustering_probability(s, 0.05) - 1.5 * float(f_d(d, 1.0))) / 0.0025,
            3 * float(kappa(d, 1.0)) / (d + 2) * sc,
        ]
        for s, d, sc in (("S2", 2, 2), ("H2", 2, -2), ("S3", 3, 6))
    }
    return {
        "rows": rows,
        "clustering": cl,
        "max_error_r02": max(abs(x["values"][0] / x["limit"] - 1) for x in rows),
        "max_error_r005": max(abs(x["values"][2] / x["limit"] - 1) for x in rows),
    }


def antipodal(run):
    """Lemma 5.2(c) and the antipodal cancellation, on g = exp(2h)|dx|^2, h = -|x|^2/4 + x_1^3/6."""
    m, x, rows = conformal.ASYMMETRIC, np.zeros(2), []
    for t in (0.25, 0.5, 0.75, 1.0):
        odd, rem = [], []
        for r in (0.4, 0.2, 0.1, 0.05):
            p, q = (conformal.lens_ratio(m, x, a, t, r) for a in (0.0, np.pi))
            p, q = (v[0] if isinstance(v, tuple) else v for v in (p, q))
            odd.append((p - q) / 2 / r**3)
            rem.append(((p + q) / 2 - float(f_d(2, t)) - float(kappa(2, t)) * 1.5 * r * r) / r**4)
        rows.append(
            {
                "t": t,
                "odd": odd,
                "remainder": rem,
                "odd_limit": (4 * odd[3] - odd[2]) / 3,
                "remainder_limit": (4 * rem[3] - rem[2]) / 3,
                "midpoint": -(1.5 * float(kappa(2, t)) - float(f_d(2, t)) / 12) * t / 2,
            }
        )
    return {"rows": rows}


def density(run):
    """Proposition S5.1: mean on a planted edge for the density 1 + cos(2 pi x_1)/2 on T^2, lam = 2000, computed by quadrature."""
    rho = lambda s: 1 + 0.5 * np.cos(2 * np.pi * s)
    x0, lam, rows = 1 / 3, 2000, []
    for r in (0.01, 0.02, 0.04):
        for t in (0.75, 1.0):
            n = lam / (np.pi * r * r)
            p, q = x0 - t * r / 2, x0 + t * r / 2
            half = lambda s, c: np.sqrt(max(0.0, r * r - (s - c) ** 2))
            disc = lambda c: n * quad(lambda s: 2 * half(s, c) * rho(s), c - r, c + r, epsrel=1e-11)[0]
            both = (
                n * quad(lambda s: 2 * min(half(s, p), half(s, q)) * rho(s), q - r, p + r, points=[x0], epsrel=1e-11)[0]
            )
            mp, mq = disc(p), disc(q)
            f, lp = float(f_d(2, t)), lam * rho(p)
            mu = t * r * abs(np.pi * np.sin(2 * np.pi * p) / rho(p))
            sg = np.sqrt(2 * (1 - f) / lp)
            a = mu / sg
            pred = -0.5 * f * (sg * (2 * norm.pdf(a) + a * (2 * norm.cdf(a) - 1)) - sg * np.sqrt(2 / np.pi))
            rows.append(
                {
                    "r": r,
                    "t": t,
                    "prediction": float(pred),
                    "first_order": -0.5 * f * mu,
                    **{k: edge_mean(k, both, mp - both, mq - both) - MEAN[k](lp, f) for k in ("JL+", "Sorensen")},
                }
            )
    return {"rows": rows, "lam": lam}


def _sphere_fraction(d, r, t, _q=np.polynomial.legendre.leggauss(120)):
    from scipy.special import betainc

    x, w = (_q[0] + 1) / 2, _q[1] / 2
    h = t * r / 2
    th = h + (r - h) * x**2
    c = np.clip(np.tan(h) / np.tan(th), 0, 1)
    num = (w * 2 * x * (r - h) * np.sin(th) ** (d - 1) * betainc((d - 1) / 2, 0.5, 1 - c**2)).sum()
    return min(1.0, float(num / (w * r * np.sin(r * x) ** (d - 1)).sum()))


def spheres(run):
    """Proposition 5.3 on the round spheres S^2, ..., S^7, by quadrature."""
    rows = []
    for stat in ("JL+", "JL-", "Sorensen"):
        for d in range(2, 8):
            for lam in (3, 30, 300):
                th, sc, rem = theta(stat, d, lam), d * (d - 1), []
                for r in (0.4, 0.2, 0.1):
                    wm, w0 = WQ * np.sin(TQ * r) ** (d - 1), WQ * TQ ** (d - 1)
                    on, flat = [MEAN[stat](lam, _sphere_fraction(d, r, t)) for t in TQ], [
                        MEAN[stat](lam, float(f)) for f in f_d(d, TQ)
                    ]
                    rem.append(float((wm @ on / wm.sum() - w0 @ flat / w0.sum() - th * sc * r * r) / r**4))
                rows.append({"stat": stat, "d": d, "lam": lam, "theta": th, "remainder": rem})
    return {
        "rows": rows,
        "max_abs": max(abs(v) for x in rows for v in x["remainder"]),
        "max_change": max((max(x["remainder"]) - min(x["remainder"])) / abs(np.mean(x["remainder"])) for x in rows),
    }


def constants(run):
    """v_Phi for d = 2, sigma_d^2, and the curvature coefficients."""
    m, reps = (16, 4) if run.scale == "paper" else (13, 2)
    return {
        "v": {k: smooth_constant(k, m, reps) for k in ("Sorensen", "Salton", "Jaccard")},
        "sigma2": {d: kink_constant(d, 20 if run.scale == "paper" else 15) for d in (2, 3)},
        "theta_limit": {f"{k}_{d}": theta(k, d, 1e4) for k in ("JL+", "Jaccard") for d in (2, 3)},
    }


# ------------------------------------------------------------------ simulated graphs
VARIANCE = [
    (25, 2000, 1, 1500),
    (50, 2000, 10001, 1500),
    (100, 3000, 20001, 1000),
    (200, 4500, 30001, 800),
    (400, 9000, 40001, 800),
    (800, 18000, 50001, 400),
]
COVERAGE = [  # label, space, d, scalar curvature, n, lam, seed, graphs, flat runs
    ("S2_50", "sphere2", 2, 2, 50000, 50, 100001, 1000, [("torus2", 200001, 1000)]),
    (
        "S2_200",
        "sphere2",
        2,
        2,
        16000,
        200,
        300001,
        1000,
        [("torus2", 400001, 1000), ("torus2", 700001, 2000), ("torus2", 710001, 2400)],
    ),
    (
        "genus2_200",
        "genus2",
        2,
        -2,
        16000,
        200,
        800001,
        1000,
        [("torus2", 400001, 1000), ("torus2", 700001, 2000), ("torus2", 710001, 2400)],
    ),
    ("S3_30", "sphere3", 3, 6, 50000, 30, 500001, 1000, [("torus3", 600001, 1000)]),
    ("S2xS1_30", "s2xs1", 3, 2, 50000, 30, 900001, 1000, [("torus3", 600001, 1000)]),
]
ALL_EDGES = [("torus2", 2, 10000, l, 1100000 + 1000 * i, 20) for i, l in enumerate((25, 50, 100, 200, 400))] + [
    ("torus3", 3, 25000, l, 1200000 + 1000 * i, 20) for i, l in enumerate((25, 50, 100, 200))
]
SHOWN = ("Sorensen",) + JL


def all_edges(run):
    """Theorem A(i): largest deviation from f_d(t) over all edges, in units of eps_n."""
    out = []
    for space, d, n, lam, seed, graphs in ALL_EDGES:
        o = run(space, n, lam, seed, graphs, deviations=True)
        eps = np.sqrt(np.log(n) / lam)
        out.append(
            {
                "d": d,
                "n": n,
                "lam": lam,
                "graphs": len(o),
                "edges": float(o[:, 2].mean()),
                "total_edges": float(o[:, 2].sum()),
                "JL+": [float(o[:, 9].mean()), float((o[:, 9] / eps).min()), float((o[:, 9] / eps).max())],
                "Sorensen": [float(o[:, 10].mean()), float((o[:, 10] / eps).min()), float((o[:, 10] / eps).max())],
            }
        )
    return {
        "rows": out,
        "total_edges": sum(x["total_edges"] for x in out),
        **{
            k: [min(x[s][1] for x in out), max(x[s][2] for x in out)]
            for k, s in (("range_upper", "JL+"), ("range_sorensen", "Sorensen"))
        },
    }


def variance(run):
    """Theorem D: variances of the centred averages on T^2, and lengths of the intervals."""
    out, boot = [], np.random.default_rng(0)
    for lam, n, seed, graphs in VARIANCE:
        A, _, _ = centred_averages(run("torus2", n, lam, seed, graphs), 2)
        G = len(A["JL+"])
        th = {k: theta(k, 2, lam) for k in SHOWN + ("Jaccard",)}
        var = {k: float(A[k].var(ddof=1)) for k in th}
        se = {k: float(np.std([A[k][boot.integers(0, G, G)].var(ddof=1) for _ in range(300)])) for k in th}
        out.append(
            {
                "lam": lam,
                "n": n,
                "graphs": G,
                "n_var": {k: [n * var[k], n * se[k]] for k in th},
                "length": {k: float(np.sqrt(var[k] / var["Sorensen"]) * th["Sorensen"] / th[k]) for k in th},
            }
        )
    return {"rows": out}


def coverage(run):
    """Theorem E: coverage of the intervals, with the spread s taken from flat tori."""
    out = {}
    for label, space, d, scal, n, lam, seed, graphs, flat in COVERAGE:
        A, lh, N = centred_averages(run(space, n, lam, seed, graphs), d)
        F, _, _ = centred_averages(np.vstack([run(s, n, lam, a, g) for s, a, g in flat]), d)
        rows = {}
        for k in A:
            s = F[k].std(ddof=1)
            unit = unit_signal(k, d, lh, N, VOLUME[space])
            z = (A[k] - unit * scal) / s
            est = A[k] / unit
            half = norm.ppf(0.975) * s / unit
            rows[k] = {
                "cover95": float((abs(z) < norm.ppf(0.975)).mean()),
                "cover90": float((abs(z) < norm.ppf(0.95)).mean()),
                "bias": float(z.mean()),
                "half_length": float(half.mean()),
                "estimate": float(est.mean()),
                "estimate_sd": float(est.std(ddof=1)),
                "n_lam_var": n * lam * float(s) ** 2,
                "relative_se": float(np.sqrt(2 / (len(F[k]) - 1))),
                "nearest_even": float((np.round(est / 2) * 2 == scal).mean()),
            }
        out[label] = {
            "space": space,
            "d": d,
            "n": n,
            "lam": lam,
            "scal": scal,
            "graphs": len(N),
            "flat_graphs": len(F["JL+"]),
            "rows": rows,
        }
    return out
