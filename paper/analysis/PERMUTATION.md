# Pooled detection after shuffling labels within residues

## Question

How much pooled discrimination would remain if the assay class counts at every residue stayed exactly as observed, but labels were exchangeable among the scored substitutions there? This comparison keeps the original scores, positions, sample sizes and class composition. It changes which substitution at a given residue receives each label.

## Samples

- Run the low versus reference and high versus reference comparisons separately. Exclude the opposite tail and all other classes before ranking, counting or shuffling
- Use the KCNQ4 current classes and normal controls from S2. Exclude substitutions classified by a voltage shift. Use the KCNH2 current bins from S10a and combine low and partial loss in KCNQ1 from S9a
- Use the dbNSFP matched set in the main KCNQ1 comparison and all available AlphaMissense scores from the map for the extension. The extension overlaps the main sample
- Remove substitutions missing the predictor under study. Reverse the ESM-1b log likelihood ratio in KCNQ4 and KCNH2. S9a already has the reversed sign. Use 1 minus the LoGoFunc neutral probability for detection
- Count the altered class as positive for both outcomes. Higher predictor scores indicate greater predicted impact

## Conditional distribution

Assign pooled ranks to the scored observations in each comparison, from lowest to highest, using average ranks for ties. Let P and Q be the total numbers of altered and reference variants. Let R be the sum of the P altered ranks. The pooled AUROC is

```
A = (R - P(P + 1)/2) / (P Q).
```

At residue j with n_j scored substitutions and k_j altered substitutions, select an equally likely subset of size k_j to receive the altered label. These selections are independent across residues. A site with only one class keeps its labels in every draw and still contributes to the pooled ranks. The implementation samples a subset of the smaller class and takes its complement if necessary. Subsets that yield the same rank sum retain their full multiplicity.

Let m_j and s_j² denote the mean and sample variance of the pooled ranks at residue j. Sampling without replacement gives the exact moments

```
E[R]   = sum_j k_j m_j
Var[R] = sum_j k_j (n_j - k_j) s_j² / n_j.
```

The variance contribution is zero for sites with one class, including singleton sites. Substituting E[R] in the AUROC formula gives the expected AUROC. The standard deviation is sqrt(Var[R]) / (P Q).

The conditional expectation can differ markedly from 0.5. Residues with unusually high predictor scores can still have disproportionately many altered substitutions after shuffling. Only mixed residues permit reassignment. The observed AUROC minus the conditional expectation measures the change in the pooled ranking relative to this exchangeability model. This difference cannot be interpreted as a causal fraction of the score attributable to substitution or position. It also need not agree in sign with the matched AUROC minus 0.5. The pooled statistic includes pairs from different residues, whereas the matched analysis uses only pairs from the same residue with different weighting.

## Output and validation

S12 contains 42 comparisons across three assays, seven predictors and two contrasts, plus the two extended KCNQ1 comparisons. The six counts distinguish all scored substitutions and positions from the subset at residues containing both labels. Each row reports the observed pooled AUROC, its exact conditional expectation, the 2.5th and 97.5th percentiles of 50,000 draws, and the observed value minus its expectation. These pointwise permutation ranges describe reassignment of the observed labels. They provide neither confidence intervals for population performance nor a correction for multiple testing. They do not propagate assay uncertainty.

The generator uses NumPy PCG64 and seed 20261214. The implementation spawns one stream per dataset and contrast in the order in the script, then a substream for each distinct score coverage pattern. Predictors with identical coverage in a contrast share the same permutations. Percentiles use linear interpolation. The JSON file records the settings, analytic null standard deviations, absolute differences between the simulated and exact means, Monte Carlo standard errors of the means and all table rows.

The script checks every pooled AUROC and both pooled and mixed class counts against S3, S10b or S9b. The number of mixed residues must also match. Input tables use round-trip floating point parsing to preserve ties in the original allele averages. All 44 observed AUROCs agree within 1e-12, and the largest simulation discrepancy is 2.12 Monte Carlo standard errors or less in the pinned environment. The unit tests also enumerate all 54 label assignments for a small example with ties, fixed positions and unequal class counts and compare the resulting distribution with direct pair counting.

From the paper/ directory, after generating S2, S3, S9a, S9b, S10a and S10b, run

```sh
python3 analysis/a8_permutation.py
python3 -m unittest discover -s analysis -p 'test_a8_permutation.py'
```
