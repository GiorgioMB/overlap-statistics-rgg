"""Figures, LaTeX macros and table rows for the manuscript, from the finished results."""

import json, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .theory import JL

NAME = {
    "Sorensen": "Sørensen",
    "Jaccard": "Jaccard",
    "JL+": r"$\mathrm{JL}^{+}$",
    "JLm": r"$\mathrm{JL}^{\mathrm{m}}$",
    "JL-": r"$\mathrm{JL}^{-}$",
}
SHOWN = ("Sorensen",) + JL
SPACE = {
    "S2_50": "$S^2$",
    "S2_200": "$S^2$",
    "genus2_200": "genus two",
    "S3_30": "$S^3$",
    "S2xS1_30": r"$S^2\times S^1$",
}
NO_DATE = {"CreationDate": None}  # so that an unchanged figure gives an unchanged file
big = lambda n: f"{n:,.0f}".replace(",", "{,}")
signed = lambda x, k: f"${x:+.{k}f}$"


def figures(L, out):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "mathtext.fontset": "cm",
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    o, e = L("one_edge"), np.array(L("one_edge")["edges"])
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), sharex=True, sharey=True)
    for a, k in zip(ax, ("Sorensen", "JL+")):
        for lam, col in ((100, "0.6"), (1000, "tab:blue")):
            a.stairs(o["curves"][f"{k}_{lam}"], e, color=col, lw=1.1, label=rf"$\lambda={lam}$")
        a.plot(*o["curves"][f"{k}_limit"], "k-", lw=1.1, label="limit")
        a.axvline(0, color="0.8", lw=0.6, zorder=0)
        a.set_title(NAME[k] + (r" ($\gamma=0$)" if k == "Sorensen" else r" ($\gamma=-\frac{1}{2}$)"), fontsize=9)
        a.set_xlabel(r"$\sqrt{\lambda}\,(\Phi-\varphi(t))$")
        a.set_xlim(-1.9, 1.7)
    ax[0].set_ylabel("density")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_one_edge.pdf"), metadata=NO_DATE)
    plt.close(fig)
    v, c = L("variance")["rows"], L("constants")
    lam = [r["lam"] for r in v]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for k, mk, col in (("Jaccard", "s", "tab:orange"), ("Sorensen", "o", "tab:blue")):
        y, s = np.array([np.array(r["n_var"][k]) * r["lam"] / 4 for r in v]).T
        ax[0].errorbar(lam, y, 2 * s, fmt=mk, ms=4, color=col, capsize=2, lw=0.9, label=NAME[k])
        ax[0].axhline(c["v"][k][0], color=col, lw=0.9, ls="--")
    ax[0].set_ylim(0, 0.14)
    ax[0].set_ylabel(r"$\frac{1}{4}\,n\lambda\,\mathrm{Var}\,\hat\Phi_n$")
    ax[0].set_title("smooth", fontsize=9)
    for k, mk, col in (("JL-", "v", "tab:red"), ("JLm", "D", "tab:purple"), ("JL+", "^", "tab:green")):
        y, s = np.array([np.array(r["n_var"][k]) / 4 for r in v]).T
        ax[1].errorbar(lam, y, 2 * s, fmt=mk, ms=4, color=col, capsize=2, lw=0.9, label=NAME[k])
    ax[1].axhline(c["sigma2"]["2"][0], color="k", lw=0.9, ls="--")
    ax[1].set_yscale("log")
    ax[1].set_ylabel(r"$\frac{1}{4}\,n\,\mathrm{Var}\,\hat\Phi_n$")
    ax[1].set_title("kinked", fontsize=9)
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(lam, [str(x) for x in lam])
        a.minorticks_off()
        a.set_xlabel(r"$\lambda$")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_variance.pdf"), metadata=NO_DATE)
    plt.close(fig)


def export(out):
    L = lambda n: json.load(open(os.path.join(out, n + ".json")))
    figures(L, os.path.join(out, "figures"))
    idn, fm, one, ln, dn, sp, co, ae, va, cv = map(
        L,
        (
            "identity",
            "flat_means",
            "one_edge",
            "lens_volumes",
            "density",
            "spheres",
            "constants",
            "all_edges",
            "variance",
            "coverage",
        ),
    )
    row = {r["lam"]: r for r in va["rows"]}
    s2 = cv["S2_200"]
    every = [c["rows"][k] for c in cv.values() for k in SHOWN]
    lim = 4 * co["sigma2"]["2"][0]
    early = [row[l]["length"][k] for l in (25, 50, 100, 200) for k in JL]
    surf = [cv[c]["rows"][k]["nearest_even"] for c in ("S2_200", "genus2_200") for k in SHOWN]
    den = [abs(r["JL+"] / r["prediction"] - 1) for r in dn["rows"]]
    m = {
        "IdentityCases": big(idn["cases"]),
        "IdentityTop": idn["top"],
        "FlatComparisons": fm["comparisons"],
        "FlatMaxZ": f"{fm['max_abs_z']:.1f}",
        "FlatSamples": f"{fm['samples'] / 1e6:g}",
        "KolmogorovScaled": f"{one['max_scaled']:.1f}",
        "LensErrorLarge": f"{100 * ln['max_error_r02']:.1f}",
        "LensErrorSmall": f"{100 * ln['max_error_r005']:.2f}",
        "SphereMax": f"{sp['max_abs']:.3f}",
        "SphereChange": f"{100 * sp['max_change']:.1f}",
        "EdgesTotal": f"{ae['total_edges'] / 1e8:.1f}",
        "UpperLow": f"{ae['range_upper'][0]:.2f}",
        "UpperHigh": f"{ae['range_upper'][1]:.2f}",
        "SorLow": f"{ae['range_sorensen'][0]:.2f}",
        "SorHigh": f"{ae['range_sorensen'][1]:.2f}",
        "VSor": f"{co['v']['Sorensen'][0]:.4f}",
        "VSal": f"{co['v']['Salton'][0]:.4f}",
        "VJac": f"{co['v']['Jaccard'][0]:.4f}",
        "SigmaTwo": f"{1e4 * co['sigma2']['2'][0]:.2f}",
        "SigmaThree": f"{1e4 * co['sigma2']['3'][0]:.2f}",
        "KinkLow": f"{min(row[l]['n_var']['JL+'][0] for l in (200, 400, 800)) / lim:.2f}",
        "KinkHigh": f"{max(row[l]['n_var']['JL+'][0] for l in (200, 400, 800)) / lim:.2f}",
        "ShorterMin": f"{100 * (1 - max(early)):.0f}",
        "ShorterMax": f"{100 * (1 - min(early)):.0f}",
        "LongerFour": f"{row[400]['length']['JL+']:.1f}",
        "LongerEight": f"{row[800]['length']['JL+']:.1f}",
        "MidEight": f"{row[800]['length']['JLm']:.2f}",
        "LowerEight": f"{row[800]['length']['JL-']:.2f}",
        "FlatGraphs": big(s2["flat_graphs"]),
        "Graphs": big(s2["graphs"]),
        "CoverLow": f"{100 * min(r['cover95'] for r in every):.1f}",
        "CoverHigh": f"{100 * max(r['cover95'] for r in every):.1f}",
        "CoverSE": f"{100 * np.sqrt(0.0475 / s2['graphs']):.1f}",
        "BiasMax": f"{max(abs(r['bias']) for r in every):.2f}",
        "EulerLow": f"{100 * min(surf):.1f}",
        "EulerHigh": f"{100 * max(surf):.1f}",
        "DensityError": f"{100 * max(den):.1f}",
        "DensityShiftLow": f"{min(abs(r['JL+']) for r in dn['rows'] if r['r'] == 0.04):.4f}",
        "DensityShiftHigh": f"{max(abs(r['JL+']) for r in dn['rows'] if r['r'] == 0.04):.4f}",
        "DensitySor": f"{1e4 * max(abs(r['Sorensen']) for r in dn['rows']):.0f}",
    }
    for k, s in (("Sorensen", "Sor"), ("Jaccard", "Jac")):
        r = s2["rows"][k]
        m["Sim" + s] = f"{r['n_lam_var'] / 4:.4f}"
        m["Sim" + s + "SE"] = f"{r['n_lam_var'] / 4 * r['relative_se']:.4f}"
    geo = {
        "S2": (r"$S^2$", r"$\frac32$"),
        "H2": (r"$H^2$", r"$-\frac32$"),
        "S3": (r"$S^3$", r"$\frac{16}5$"),
        "S2xR_S": (r"$S^2\times\R$, $v$ along $S^2$", r"$\frac75$"),
        "S2xR_R": (r"$S^2\times\R$, $v$ along $\R$", r"$\frac25$"),
    }
    R = {
        "Coverage": [
            f"{SPACE[k]} & {big(c['n'])} & {c['lam']} & {np.sqrt(c['n']):.0f} & {c['scal']}".replace("& -", "& $-$")
            + "".join(f" & {100 * c['rows'][s]['cover95']:.1f} ({c['rows'][s]['half_length']:.1f})" for s in SHOWN)
            for k, c in cv.items()
        ],
        "Lens": [
            (f"{geo[x['geometry']][0]} & {geo[x['geometry']][1]}" if x["t"] == 0.25 else " & ")
            + f" & {x['t']:.2f}"
            + "".join(f" & {signed(v, 6)}" for v in x["values"] + [x["limit"]])
            for x in ln["rows"]
        ],
        "Antipodal": [
            w
            for x in L("antipodal")["rows"]
            for w in (
                f"{x['t']:.2f} & odd part & "
                + " & ".join(signed(1e3 * v, 3) for v in x["odd"] + [x["odd_limit"], x["midpoint"]]),
                " & remainder & "
                + " & ".join(signed(1e3 * v, 3) for v in x["remainder"] + [x["remainder_limit"]])
                + " & ",
            )
        ],
        "AllEdges": [
            f"{x['d']} & {big(x['n'])} & {x['lam']} & {big(x['edges'])}"
            + "".join(f" & {x[s][0]:.3f} & {x[s][1]:.2f}--{x[s][2]:.2f}" for s in ("Sorensen", "JL+"))
            for x in ae["rows"]
        ],
        "Density": [
            f"{x['r']:.2f} & {x['t']:.2f} & {signed(x['JL+'], 5)} & {signed(x['prediction'], 5)} & {signed(x['first_order'], 5)} & {signed(x['Sorensen'], 5)}"
            for x in dn["rows"]
        ],
    }
    with open(os.path.join(out, "paper_numbers.tex"), "w") as fh:
        fh.write(
            "% Written by `python reproduce.py export`; do not edit by hand.\n"
            + "".join(f"\\newcommand{{\\Num{k}}}{{{v}}}\n" for k, v in m.items())
        )
        fh.write("".join(f"\\newcommand{{\\Rows{k}}}{{%\n" + "\\\\\n".join(v) + "\\\\}\n" for k, v in R.items()))
