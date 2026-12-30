# residue_matched

Residue matched benchmarking of variant effect scores, and the analysis code of the paper that describes it.

A pooled benchmark compares every altered substitution with every reference substitution in a protein. Nearly all of those pairs compare two different residues, so the pooled statistic rewards a score for knowing which residues are sensitive and says little about whether it can tell one replacement from another at the same residue. This package measures the two separately.

## The paper

**Residue matched benchmarking separates what missense variant predictors know about a position from what they know about a substitution**

Zhou Quan Eric Gao and Linda Shi. Manuscript in preparation, 2026.

### Abstract

**Motivation:** Benchmarks of missense variant effect predictors ask whether substitutions that alter protein function score higher than controls that do not. The controls usually come from across the protein, so a predictor can perform well from position alone, by knowing which residues are sensitive. Yet substitutions at one residue can leave function normal, enhance it or reduce it; whether a predictor tells them apart is seldom tested.

**Results:** We describe residue matched benchmarking, which compares each substitution with controls within its own residue and calculates exactly what each predictor owes to position. With controls from across the protein, seven predictors detected enhanced and reduced current in the potassium channel KCNQ4. For enhanced current, position alone accounted for that performance, and within residues, detection fell to chance, whereas reduced current remained detectable. Two further potassium channel assays showed the same advantage in detecting reduced function, and in CARD11 and glucokinase, 95 ProteinGym predictors failed to detect enhanced function within residues. Across 201 ProteinGym assays, typically fewer than 1% of the substitution pairs compared across the protein shared a residue, and position alone achieved most of the best predictor's performance; within residues, that predictor's margin over a substitution matrix more than halved. Benchmark performance thus largely reflects position; reporting it across the protein and within residues shows how much of it concerns the substitution itself.

### Figures

The figures of the paper are in [paper/figures](paper/figures), each as PNG and PDF.

| Figure | Title |
|---|---|
| [Figure 1](paper/figures/Fig1.png) | Detection of altered KCNQ4 function across the protein |
| [Figure 2](paper/figures/Fig2.png) | Effects of residue position and current amplitude on detection |
| [Figure 3](paper/figures/Fig3.png) | Which information survives a shuffle at the same residue? |
| [Figure 4](paper/figures/Fig4.png) | Predicting the direction of a change in KCNQ4 function |
| [Figure 5](paper/figures/Fig5.png) | Ranking across potassium channel assays |
| [Figure 6](paper/figures/Fig6.png) | Position and substitution beyond enhanced KCNQ4 current |
| [Figure S1](paper/figures/FigS1.png) | Prediction errors and mechanism calls in the clinical panel |
| [Figure S2](paper/figures/FigS2.png) | Prediction errors and stability by disease mechanism |
| [Figure S3](paper/figures/FigS3.png) | Channel position and structural context |

## What is here

| Folder | Contents |
|---|---|
| `residue_matched/`, `tests/` | the Python package and its tests |
| `paper/` | the scripts, results, tables and figures of the paper; start with [paper/README.md](paper/README.md) |
| [DATA_SOURCES.md](DATA_SOURCES.md) | every data set of another group that the paper uses, with its licence |

## Install

Python 3.10 or later with numpy, scipy and pandas.

```
pip install .
python -m pytest -q
```

The tests compare every statistic with a brute force calculation over all pairs, check the exact expectation against explicit shuffles and the bootstrap against explicit resampling. When Table S2 of the paper is present (`paper/supplement/Table_S2_kcnq4_assay_variants.csv`), one further test reproduces its published values for KCNQ4.

## What it computes

For one score, one altered class and one reference class:

| Statistic | Meaning |
|---|---|
| `across` | AUROC of every altered against every reference substitution in the protein |
| `altered_fixed` | altered substitutions at eligible residues against every reference substitution |
| `eligible` | altered against reference, both restricted to eligible residues |
| `within` | AUROC inside each eligible residue, combined with van Elteren weights ab / (a + b + 1) |
| `expected` | exact expectation of `across` when labels are shuffled inside residues, which is what position alone gives |
| `control_swap` | `eligible` minus `altered_fixed`: the effect of moving the controls, with the altered group held fixed |
| `across_minus_expected` | what the score adds to the pooled AUROC beyond position |

A residue is eligible when it has at least one altered and one reference substitution with a score. Scores are oriented so that higher means a larger predicted effect, and ties count one half. Intervals come from a bootstrap over residues: residues are drawn with replacement and every substitution at a drawn residue enters with its multiplicity.

The package also provides a Monte Carlo shuffle of labels inside residues, a comparison of pairs at the same residue by a continuous measurement with no class boundary, and BLOSUM62 as a baseline that knows the two amino acids and nothing about the protein.

## Use

```python
import pandas as pd
from residue_matched import ResiduePanel, benchmark_table

table = pd.read_csv("variants.csv")            # one row per substitution
panel = ResiduePanel(table["position"], draws=5000, seed=0)
ladder = panel.ladder(table["score"], table["class"] == "reduced", table["class"] == "normal")
print(ladder["across"].estimate, ladder["within"].estimate, ladder["expected"].estimate)
print(ladder["control_swap"].as_dict())

summary = benchmark_table(table, position="position", scores=["score_a", "score_b"],
                          altered=table["class"] == "reduced", reference=table["class"] == "normal",
                          wild_type="wt", mutant="mt")   # adds the BLOSUM62 baseline
```

From the command line:

```
python -m residue_matched variants.csv --position position --label class \
    --altered reduced --reference normal --scores score_a score_b \
    --wild-type wt --mutant mt --out benchmark.csv
```

`--flip` reverses the sign of scores for which higher means fitter.

## Reproducing the paper

[paper/README.md](paper/README.md) lists which script writes each figure and table, and how to recompute them. Some inputs come from other groups under terms that do not let us redistribute them; `paper/restore_inputs.py` fetches those from their sources.

## Citation

Gao ZQE, Shi L. Residue matched benchmarking separates what missense variant predictors know about a position from what they know about a substitution. Manuscript in preparation, 2026.

## Licence

The code is under the MIT licence (LICENSE). Data from other groups keep the terms of their sources (DATA_SOURCES.md).
