#!/usr/bin/env python3
"""Reproduces every number, table and figure of the paper and its supplement.

    python reproduce.py all                     # everything at the size of the paper, on all cores
    python reproduce.py all --scale smoke       # everything at reduced size; tests the installation
    python reproduce.py list                    # what each experiment produces
    python reproduce.py coverage                # one experiment
    python reproduce.py all --budget 1800       # stop after about 1800 s; the same command resumes
    python reproduce.py export                  # rewrite figures and paper_numbers.tex from finished results

Results go to results/<scale>/*.json, figures to results/<scale>/figures/, and the LaTeX macros and table rows that
the manuscript inputs to results/<scale>/paper_numbers.tex.  Simulated graphs are cached in cache/<scale>/; delete
that directory to start from scratch."""

import argparse
import json
import os
import sys
import time

from overlap import experiments
from overlap.export import export
from overlap.simulation import ROOT, OutOfTime, Runner

ITEMS = {
    "identity": "Lemma 3.2: all counts up to 40",
    "flat_means": "Lemma 3.3: Monte Carlo check",
    "one_edge": "Theorem A(ii): Figure 1",
    "lens_volumes": "Proposition 4.1, Corollary 4.2: Table S1",
    "antipodal": "Lemma 5.2: Table S2",
    "density": "Proposition S5.1: Table S4",
    "spheres": "Proposition 5.3: spheres of dimension 2 to 7",
    "constants": "variance constants of Theorem D",
    "all_edges": "Theorem A(i): Table S3",
    "variance": "Theorem D: Figure 2",
    "coverage": "Theorem E: Table 3",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("item", choices=[*ITEMS, "all", "export", "list"])
    parser.add_argument("--scale", choices=("paper", "smoke"), default="paper")
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="chunks of graphs simulated in parallel (default: all cores)",
    )
    parser.add_argument("--budget", type=float, help="stop after this many seconds; rerun the same command to resume")
    args = parser.parse_args()
    if args.item == "list":
        print("\n".join(f"{name:13s} {what}" for name, what in ITEMS.items()))
        return 0
    out = os.path.join(ROOT, "results", args.scale)
    os.makedirs(out, exist_ok=True)
    if args.item != "export":
        run = Runner(args.scale, args.budget, args.jobs)
        for name in ITEMS if args.item == "all" else [args.item]:
            done, start = os.path.join(run.cache, name + ".done"), time.time()
            if args.item == "all" and args.budget and os.path.exists(done):
                continue  # finished in an earlier call of a budgeted run
            try:
                if args.budget and start - run.t0 > args.budget:
                    raise OutOfTime
                result = getattr(experiments, name)(run)
            except OutOfTime:
                print(f"{name}: time budget reached; run the same command again to resume")
                return 1
            with open(os.path.join(out, name + ".json"), "w") as fh:
                json.dump(result, fh, indent=1)
            open(done, "w").close()
            print(f"{name}: {time.time() - start:.0f} s", flush=True)
    if args.item in ("all", "export"):
        export(out)
        print("wrote", os.path.relpath(os.path.join(out, "paper_numbers.tex")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
