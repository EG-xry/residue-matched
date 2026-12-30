# Surface abundance sensitivity analysis

This exploratory analysis asks whether lower channel function is still easier to detect among variants that pass a surface abundance filter. The filter applies to all three functional groups, including the reference substitutions.

## Data and exclusions

- [Harvey et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13685394/) measured KCNQ1 surface abundance and inferred function in separate assays. Both measurements here use variant-only expression. The [pinned source](https://github.com/GlazerLab/KCNQ1_MAVE/tree/a174fe641d07000d98495af0eff8bd638fedf322/Analysis) is `replication/kcnq1/KCNQ1Scores2_6.1.26.csv`. Match `mutation` to Table S9a. The authors' R script `Validation of KCNQ1 scores 5.20.26.R`, lines 184 to 215 and 1015 to 1036, defines separate intervals for abundance and inferred function
- The 541 synonymous abundance scores give a mean ± 1.96 sample SD of 0.610 to 1.290 after rounding. No missense score equals either boundary. Of 12,223 missense variants, 8,130 fall within the interval, 3,654 below it, 305 above it and 134 lack abundance scores. Retain only the 8,130 in range for the restricted analysis. Keep the original function boundaries of 0.580 and 1.391, combining low and partial loss
- Of the 12,223 variants, 1,253 lack a function score, including all 112 flagged for drug binding. A further 13 lack AlphaMissense scores. The extended analysis includes 10,957 substitutions. The matched analysis includes 3,554 with all seven predictors. These panels overlap
- [Ng et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9300756/) measured KCNH2 trafficking with variant alone and peak tail current with wild type present. Match `KCNH2` on sheet `Table S1` of `replication/current/source/Ng2022_KCNH2_TableS1.xlsx` to `hgvs_protein` in `replication/current/kcnh2_variants.csv` (Table S10a before the header prefix). All 458 substitutions have both measurements and all seven scores. Keep the original current boundaries of 0.6084 and 1.4884
- Ng et al. describe a reduction of at least 50% in trafficking as moderate to severe. We retain the 269 scores above 0.50, excluding p.Ala34Gly at exactly 0.50. The alternative retains the 243 above 0.61, the upper category displayed in their Fig. 3A. Both filters have only a lower bound. Neither defines a validated interval for normal trafficking in the heterozygous assay

Table S13a includes the source row (one based, including headers), outcome, surface score, eligibility for each panel before filtering and the abundance filters separately. A missing KCNQ1 abundance score fails the filter. An empty filter field indicates that the rule applies to the other gene. The statuses record the first applicable exclusion.

## Comparisons

Table S13b gives equal weight to each site with low, reference and high substitutions. At each site, compare all low versus reference and all high versus reference pairs. Count higher predicted damage as one and ties as half. ESM-1b uses the negative log likelihood ratio and LoGoFunc uses one minus neutral probability. Subtract high detection AUROC from low detection AUROC.

1. `baseline` includes all sites with all three functional groups before filtering
2. `same_sites_before` retains the sites that still contain all three groups after filtering, using their original substitutions
3. `same_sites_after` uses the same sites and only substitutions that pass. The paired change subtracts the second gap from the third

Resample contributing sites with replacement 5,000 times using NumPy default_rng, seed 20261214. Keep each site's substitutions together and use identical draws for both tails, all predictors and paired stages. Bounds are pointwise 2.5th and 97.5th percentiles. Sampling contributing sites directly fixes the site count, so bounds can differ slightly from S9b and S11. The bootstrap conditions on the observed assay labels and filters. It excludes uncertainty in individual measurements. The sparse flag marks fewer than ten sites as a descriptive warning.

The separate `pair_` columns allow each tail to use all sites where that tail and a reference coexist. A site with a cases and b references receives weight ab/(1+a+b). These columns use different sites for each tail. Pool counts precede site selection. Both are omitted from the intermediate stage.

## Interpretation and validation

- In the extended KCNQ1 panel, 33 of 75 sites retain all three groups. The filter removes at least one substitution from 26 of those 33. The same-site gap changes from 0.150 to 0.131. The paired change is −0.019 (95% interval −0.088 to 0.043). As in Table 5, bounds are rounded outwards. The data allow attenuation or a small increase
- In the matched KCNQ1 panel, six of 13 sites remain. Only three of those six lose any substitutions. In KCNH2, both filters leave three of 15 sites. All substitutions at those three pass both filters, so a zero paired change follows by construction. These small panels give little information on the effect of the filter
- Conditioning on surface abundance changes which variants and sites contribute. Variants still differ in abundance, measurement precision and severity. This comparison cannot isolate gating, quantify causal mediation or establish an effect of equal magnitude in both directions

Run `python3 analysis/a9_surface.py` after `analysis/a7_kcnq1.py` and `replication/current/current.py`. SHA-256 values for the two primary inputs must match their local manifests. The analysis records all four input hashes in `results/surface.json`. After generating S11, run `python3 analysis/a9_surface.py --check` to compare saved tables and JSON with a fresh in-memory calculation. The check verifies the original estimates against S9b and S11, recomputes shared-site AUROCs by midrank sums and verifies paired interval endpoints using bootstrap site counts.
