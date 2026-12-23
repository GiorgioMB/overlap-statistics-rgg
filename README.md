# Overlap statistics on random geometric graphs

Code for *Neighbourhood-Overlap Statistics and Jost–Liu Curvature Bounds on Random Geometric Graphs* and its supplement.
One command reproduces every number, table and figure.

## Install

Python 3.9 or later and a C compiler are required.

```
git clone https://github.com/GiorgioMB/overlap-statistics-rgg
cd overlap-statistics-rgg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reproduce.py all --scale smoke     # reduced size; tests the installation
```

## Run at the size of the paper

```
python reproduce.py all                   # all cores; add --jobs 4 to use four
git diff --stat results/paper/paper_numbers.tex
```

The second command prints nothing if the run gives the numbers in the paper. Every graph has a fixed seed, so the result does
not depend on `--jobs`. On another machine the last digits in the `.json` files can differ.

- `python reproduce.py coverage` runs one experiment, and `python reproduce.py list` lists them.
- `python reproduce.py all --budget 1800` stops after about 1800 seconds. The same command resumes.
- Simulated graphs are cached in `cache/`. Delete that directory to start from scratch.

## Output

`results/paper/` contains one `.json` file for each experiment, `figures/`, and `paper_numbers.tex`. The manuscript inputs
`paper_numbers.tex`, which contains every quoted number and every table row. After a run that changes it, copy it and the
figures next to the `.tex` files.

## Paper to code

| item | experiment | function |
|---|---|---|
| Lemma 3.2 (Jost–Liu bounds) | `identity` | `experiments.identity` |
| Lemma 3.3 (flat means) | `flat_means` | `theory.MEAN`, `theory.kink_mean` |
| Theorem A(i), Table S3 | `all_edges` | `experiments.all_edges` |
| Theorem A(ii), Figure 1 | `one_edge` | `theory.edge_law`, `theory.limit_law` |
| Proposition 4.1, Corollary 4.2, Table S1 | `lens_volumes` | `lens.lens_ratio` |
| Lemma 5.2, Table S2 | `antipodal` | `conformal.lens_ratio` |
| Proposition 5.3 | `spheres` | `theory.theta` |
| Constants of Theorem D | `constants` | `theory.smooth_constant`, `theory.kink_constant` |
| Theorem D, Figure 2 | `variance` | `simulation.centred_averages` |
| Theorem E, Table 3 | `coverage` | `experiments.coverage` |
| Proposition S5.1, Table S4 | `density` | `theory.edge_mean` |

## Names

The code uses the names of the paper. `JL+` and `JL-` are the Jost–Liu upper and lower bounds, and `JLm` is their midpoint.
`JL+` is also the hub-depressed index, and `HPI` is the hub-promoted index. `lam` is the expected degree, `theta` is the
curvature coefficient (2.5), and the centred average is (2.4).

## Files

- `csrc/overlap.c` builds graphs and sums the statistics over all edges.
- `overlap/theory.py` contains closed forms and explicit sums. Nothing in it is simulated.
- `overlap/lens.py` and `overlap/conformal.py` compute lens volumes.
- `overlap/simulation.py` runs the C program and computes centred averages.
- `overlap/experiments.py` contains the experiments, and `overlap/export.py` the figures, tables and macros.

The first version of this repository, on Balanced Forman curvature, is in the history up to commit `7a2041c`.
