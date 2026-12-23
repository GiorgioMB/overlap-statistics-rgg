"""Simulated graphs: runs csrc/overlap.c, caches its output, and turns per-graph sums into centred averages."""

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.polynomial import Polynomial
from .theory import mean_bar, omega, theta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = 100
VOLUME = {
    "torus2": 1.0,
    "torus3": 1.0,
    "sphere2": 4 * np.pi,
    "sphere3": 2 * np.pi**2,
    "genus2": 4 * np.pi,
    "s2xs1": 8 * np.pi,
}


class OutOfTime(Exception):
    """The time budget is used up; finished chunks are cached, so the next call resumes."""


class Runner:
    """Runs csrc/overlap.c in chunks of CHUNK graphs, `jobs` chunks at a time.  Seeds belong to graphs, so the results
    do not depend on `jobs`."""

    def __init__(self, scale, budget=None, jobs=1):
        self.scale, self.budget, self.jobs, self.t0 = scale, budget, jobs, time.time()
        self.cache = os.path.join(ROOT, "cache", scale)
        os.makedirs(self.cache, exist_ok=True)
        self.exe, src = os.path.join(ROOT, "cache", "overlap"), os.path.join(ROOT, "csrc", "overlap.c")
        if not os.path.exists(self.exe) or os.path.getmtime(self.exe) < os.path.getmtime(src):
            compile_c(src, self.exe)

    def _chunk(self, path, arguments):
        if self.budget and time.time() - self.t0 > self.budget:
            raise OutOfTime
        out = subprocess.run([self.exe, *arguments], capture_output=True, text=True, check=True).stdout
        with open(path + ".tmp", "w") as fh:
            fh.write(out)
        os.replace(path + ".tmp", path)

    def __call__(self, space, n, lam, seed0, graphs, deviations=False):
        """One row per graph: seed, |V|, |E| and the sums documented in csrc/overlap.c."""
        if self.scale == "smoke":
            graphs = max(10, graphs // 20)
        paths, missing, tag = [], [], "_dev" if deviations else ""
        for k in range(0, graphs, CHUNK):
            m = min(CHUNK, graphs - k)
            path = os.path.join(self.cache, f"{space}_n{n}_lam{lam}_s{seed0 + k}_g{m}{tag}.txt")
            paths.append(path)
            if not os.path.exists(path):
                missing.append((path, [space, str(n), str(lam), str(seed0 + k), str(m)] + ["dev"] * deviations))
        with ThreadPoolExecutor(self.jobs) as pool:
            for future in [pool.submit(self._chunk, *x) for x in missing]:
                future.result()
        return np.vstack([np.loadtxt(p, ndmin=2) for p in paths])


def compile_c(src, exe):
    """Compiles with -march=native if the compiler supports it, and without it otherwise."""
    command = [os.environ.get("CC", "cc"), "-O3", "-o", exe, src, "-lm"]
    if subprocess.run(command + ["-march=native"], capture_output=True).returncode:
        subprocess.run(command, check=True)


def smooth_in(fun, x):
    """fun at the points x, a narrow range of mean degrees, by degree-4 interpolation."""
    lo, hi = x.min(), x.max()
    g = (lo + hi) / 2 + (hi - lo) / 2 * np.cos(np.pi * (np.arange(5) + 0.5) / 5)
    return Polynomial.fit(g, [fun(v) for v in g], 4)(x)


def centred_averages(rows, d):
    """The centred averages (2.4) of all statistics, the mean degrees and the numbers of vertices."""
    N, E, half, kink, inv, e, sor, jac = rows.T[1:9]
    upper, lower = half - kink, 3 * half - kink - 2 * E + 2 * inv - e
    sums = {"JL+": upper, "JLm": (upper + lower) / 2, "JL-": lower, "HPI": half + kink, "Sorensen": sor, "Jaccard": jac}
    lam_hat = 2 * E / N
    return {k: v / E - smooth_in(lambda x: mean_bar(k, d, x), lam_hat) for k, v in sums.items()}, lam_hat, N


def unit_signal(stat, d, lam_hat, N, volume):
    """theta(lam_hat) r_hat^2, the centred average that scalar curvature one produces."""
    return smooth_in(lambda x: theta(stat, d, x), lam_hat) * (lam_hat * volume / (N * omega(d))) ** (2 / d)
