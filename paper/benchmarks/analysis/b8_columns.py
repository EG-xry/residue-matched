#!/usr/bin/env python3
"""Write tables/Table_S0_additions.csv: one line per column of Tables S14 to S22.

    python3 -I b8_columns.py

The format is that of the manuscript's Table_S0_columns.csv (table, column, description).
The script stops if a table has a column without a description, or a description
without a column.
"""
from __future__ import annotations

import csv
from pathlib import Path

TAB = Path(__file__).resolve().parent.parent / "tables"

CI = "95% residue bootstrap interval"
SCORE = "Predictor, or BLOSUM62 (negative matrix entry of the two amino acids)"

D = {
    "Table_S14_substitution_matrix_baseline.csv": {
        "assay": "Assay and panel (KCNQ4, KCNH2, KCNQ1 matched to seven predictors, KCNQ1 extended)",
        "contrast": "Altered class against its normal or reference class",
        "score": SCORE + ", or Grantham distance",
        "within": "AUROC within residues, combined with van Elteren weights",
        "lo": f"Lower limit of the {CI} of within", "hi": f"Upper limit of the {CI} of within",
        "minus_blosum62": "within of this score minus within of BLOSUM62, on the substitutions this score covers",
        "d_lo": f"Lower limit of the {CI} of minus_blosum62", "d_hi": f"Upper limit of the {CI} of minus_blosum62",
        "pooled": "AUROC across the protein",
        "residues": "Residues with both classes and a score", "n_first": "Altered substitutions at those residues",
        "n_second": "Normal or reference substitutions at those residues", "pairs": "Pairs of an altered and a normal substitution at the same residue",
    },
    "Table_S15_control_effect.csv": {
        "assay": "Assay and panel", "contrast": "Altered class against its normal or reference class", "score": "Predictor",
        "all": "AUROC across the protein, every altered against every control substitution",
        "altered_fixed": "AUROC of the altered substitutions at eligible residues against every control substitution",
        "eligible_pool": "AUROC with both groups restricted to eligible residues and pooled",
        "within": "AUROC within residues, combined with van Elteren weights",
        "swap": "eligible_pool minus altered_fixed: the change when the controls are taken from the eligible residues",
        "swap_lo": f"Lower limit of the {CI} of swap", "swap_hi": f"Upper limit of the {CI} of swap",
        "within_minus_all": "within minus all",
        "wma_lo": f"Lower limit of the {CI} of within_minus_all", "wma_hi": f"Upper limit of the {CI} of within_minus_all",
        "residues": "Eligible residues", "altered": "Altered substitutions at eligible residues",
        "controls": "Control substitutions at eligible residues",
    },
    "Table_S16a_no_class_boundaries.csv": {
        "assay": "KCNQ4 (current relative to wild type) or KCNQ1 extended panel (function score)", "score": SCORE,
        "above": "Share of same residue pairs, both above wild type, in which the substitution further from wild type scores higher",
        "above_lo": f"Lower limit of the {CI} of above", "above_hi": f"Upper limit of the {CI} of above",
        "below": "The same for pairs with both measurements below wild type",
        "below_lo": f"Lower limit of the {CI} of below", "below_hi": f"Upper limit of the {CI} of below",
        "residues_above": "Residues contributing pairs above wild type", "pairs_above": "Pairs above wild type",
        "residues_below": "Residues contributing pairs below wild type", "pairs_below": "Pairs below wild type",
    },
    "Table_S16b_boundary_sweep.csv": {
        "boundary": "Boundary for enhanced KCNQ4 current, as a multiple of wild type; controls are substitutions with normal current and activation",
        "score": "Predictor",
        "within": "AUROC within residues for current above the boundary against normal",
        "lo": f"Lower limit of the {CI} of within", "hi": f"Upper limit of the {CI} of within",
        "pooled": "AUROC across the protein", "residues": "Eligible residues",
        "n_first": "Substitutions above the boundary at eligible residues", "n_second": "Normal substitutions at eligible residues",
        "pairs": "Same residue pairs",
    },
    "Table_S16c_matched_magnitude.csv": {
        "assay": "KCNQ4 (both sides limited to a fivefold change) or KCNQ1 extended panel (both sides limited to 0.5 units of the score)",
        "score": SCORE,
        "difference_between_pair": "Size of the measured difference within a pair (fold for KCNQ4, score units for KCNQ1); any keeps all pairs",
        "above": "Share of concordant pairs with both measurements above wild type",
        "above_lo": f"Lower limit of the {CI} of above", "above_hi": f"Upper limit of the {CI} of above",
        "below": "Share of concordant pairs with both measurements below wild type",
        "below_lo": f"Lower limit of the {CI} of below", "below_hi": f"Upper limit of the {CI} of below",
        "below_minus_above": "below minus above",
        "difference_lo": f"Lower limit of the {CI} of below_minus_above", "difference_hi": f"Upper limit of the {CI} of below_minus_above",
        "residues_above": "Residues contributing pairs above wild type", "pairs_above": "Pairs above wild type",
        "residues_below": "Residues contributing pairs below wild type", "pairs_below": "Pairs below wild type",
    },
    "Table_S17_enhanced_by_residue_score.csv": {
        "score": SCORE,
        "high_scoring": "AUROC within residues, enhanced against normal KCNQ4 current, at eligible residues with a mean AlphaMissense score of at least 0.90",
        "h_lo": f"Lower limit of the {CI} of high_scoring", "h_hi": f"Upper limit of the {CI} of high_scoring",
        "other": "The same at the other eligible residues",
        "o_lo": f"Lower limit of the {CI} of other", "o_hi": f"Upper limit of the {CI} of other",
        "difference": "other minus high_scoring",
        "d_lo": f"Lower limit of the {CI} of difference", "d_hi": f"Upper limit of the {CI} of difference",
        "pairs_high": "Same residue pairs at the high scoring residues", "pairs_other": "Same residue pairs at the other residues",
    },
    "Table_S18_matched_size.csv": {
        "assay": "KCNQ4, KCNQ1 matched panel, or KCNQ1 extended panel with the lower and the higher class named "
                 "(strict: the score with two standard errors on either side lies outside the reference interval)",
        "score": "Predictor",
        "near_total": "AUROC within residues for near total loss against normal (KCNQ4 only)",
        "partial": "AUROC within residues for the lower class against normal or reference: partial loss, or the first class named in assay",
        "enhanced": "AUROC within residues for the higher class against normal or reference: enhanced current, high function, "
                    "or the second class named in assay",
        "difference": "partial minus enhanced",
        "d_lo": f"Lower limit of the {CI} of difference", "d_hi": f"Upper limit of the {CI} of difference",
    },
    "Table_S19_shuffle_power.csv": {
        "score": "Predictor", "class_": "KCNQ4 class compared with normal: enhanced or reduced current",
        "residues_with_both": "Residues at which labels can move",
        "observed_pooled": "Observed AUROC across the protein", "observed_within": "Observed AUROC within residues",
        "pooled_null": "Central 95% range of the pooled AUROC over shuffles of labels within residues",
        "within_null": "Central 95% range of the AUROC within residues over the same shuffles",
        "within_p_two_sided": "Share of shuffles with an AUROC within residues at least as far from 0.5 as observed",
        "pooled_attainable": "Smallest and largest pooled AUROC attainable by any assignment of labels within residues",
        "target_within": "Enhanced class only: AUROC within residues observed for reduced current, used as the alternative",
        "achieved_within": "Mean AUROC within residues of the simulated label sets",
        "pooled_statistic": "Share of simulated label sets whose pooled AUROC exceeds the upper limit of pooled_null",
        "within_statistic": "Share of simulated label sets whose AUROC within residues exceeds the upper limit of within_null",
    },
    "Table_S19b_observed_minus_expected.csv": {
        "comparison": "Assay and altered class, against normal or reference", "score": SCORE,
        "across": "Observed AUROC across the protein",
        "expected_from_position": "Exact expectation of across when labels are shuffled within residues",
        "difference": "across minus expected_from_position",
        "difference_lower": f"Lower limit of the {CI} of difference", "difference_upper": f"Upper limit of the {CI} of difference",
        "within": "AUROC within residues",
        "within_lower": f"Lower limit of the {CI} of within", "within_upper": f"Upper limit of the {CI} of within",
        "eligible_residues": "Residues with both classes and a score",
    },
    "Table_S20_proteingym_models.csv": {
        "model": "Model key in ProteinGym; BLOSUM62 and Assay_residue_mean (mean measurement of the other substitutions at the residue) are added here",
        "assays": "Assays with at least 20 eligible residues",
        "auc_all": "AUROC across the protein for low against reference substitutions; mean within protein, then within type of assay, then across types",
        "auc_altered_fixed": "AUROC of low substitutions at eligible residues against every reference substitution, averaged in the same way",
        "auc_eligible": "AUROC at eligible residues, pooled, averaged in the same way",
        "auc_within": "AUROC within residues, averaged in the same way",
        "auc_expected": "Expectation of auc_all when labels are shuffled within residues, averaged in the same way",
        "rho_all": "Spearman correlation with the measurement across the protein, averaged in the same way",
        "rho_residue_mean": "Spearman correlation after each score is replaced by the mean of its residue",
        "rho_within": "Mean Spearman correlation within residues with at least five substitutions",
        "icc": "Share of the variance of the scores that lies between residues",
        "name": "Model name used by ProteinGym", "model_type": "Model type assigned by ProteinGym",
        "position_share": "(auc_expected minus 0.5) divided by (auc_all minus 0.5)",
        "rank_auc_all": "Rank among the 95 models by auc_all", "rank_auc_within": "Rank among the 95 models by auc_within",
        "rank_rho_all": "Rank among the 95 models by rho_all", "rank_rho_within": "Rank among the 95 models by rho_within",
    },
    "Table_S20b_proteingym_models_vs_matrix.csv": {
        "model": "Model key in ProteinGym",
        "within_auc_minus_blosum62": "auc_within of the model minus auc_within of BLOSUM62",
        "auc_lower": "Lower limit of the 95% interval from a bootstrap over proteins", "auc_upper": "Upper limit of that interval",
        "within_rho_minus_blosum62": "rho_within of the model minus rho_within of BLOSUM62",
        "rho_lower": "Lower limit of the 95% interval from a bootstrap over proteins", "rho_upper": "Upper limit of that interval",
        "across_minus_expected": "auc_all minus auc_expected",
        "across_minus_expected_lower": "Lower limit of the 95% interval from a bootstrap over proteins",
        "across_minus_expected_upper": "Upper limit of that interval",
    },
    "Table_S21_proteingym_assays.csv": {
        "DMS_id": "Assay identifier in ProteinGym", "UniProt_ID": "Protein", "selection": "Type of assay assigned by ProteinGym",
        "binarization": "Rule by which ProteinGym set the binary label (median or manual)",
        "used": "Single substitutions", "residues": "Residues with at least one substitution",
        "low": "Substitutions labelled unfit", "reference": "Substitutions labelled fit",
        "eligible_residues": "Residues with both labels", "same_residue_pairs": "Pairs of a low and a reference substitution at the same residue",
        "same_residue_pair_share": "same_residue_pairs divided by low times reference",
        "VenusREM:auc_all": "VenusREM, AUROC across the protein", "VenusREM:auc_expected": "VenusREM, expectation from position alone",
        "VenusREM:auc_eligible": "VenusREM, AUROC at eligible residues, pooled", "VenusREM:auc_within": "VenusREM, AUROC within residues",
        "BLOSUM62:auc_all": "BLOSUM62, AUROC across the protein", "BLOSUM62:auc_expected": "BLOSUM62, expectation from position alone",
        "BLOSUM62:auc_eligible": "BLOSUM62, AUROC at eligible residues, pooled", "BLOSUM62:auc_within": "BLOSUM62, AUROC within residues",
        "best_within_model": "Model with the highest AUROC within residues in this assay", "best_within_auc": "Its AUROC within residues",
        "models_above_blosum_within": "Models, of 95, whose AUROC within residues exceeds that of BLOSUM62 in this assay",
    },
    "Table_S22_other_proteins.csv": {
        "protein": "CARD11 or Glucokinase", "class": "gain or loss (CARD11), high or low (glucokinase), each against the reference class",
        "score": "Model key in ProteinGym, or BLOSUM62",
        "across": "AUROC across the protein", "altered_fixed": "AUROC of the class at eligible residues against every reference substitution",
        "eligible": "AUROC at eligible residues, pooled", "within": "AUROC within residues",
        "expected": "Expectation of across when labels are shuffled within residues",
        "control_swap": "eligible minus altered_fixed", "within_minus_across": "within minus across",
        "across_minus_expected": "across minus expected", "within_minus_blosum62": "within of this score minus within of BLOSUM62",
    },
}
for stem in ("across", "altered_fixed", "eligible", "within", "expected", "control_swap", "within_minus_across",
             "across_minus_expected", "within_minus_blosum62"):
    D["Table_S22_other_proteins.csv"][stem + "_lower"] = f"Lower limit of the {CI} of {stem}"
    D["Table_S22_other_proteins.csv"][stem + "_upper"] = f"Upper limit of the {CI} of {stem}"

rows = []
for name in sorted(p.name for p in TAB.glob("Table_S[12]*.csv")):
    with open(TAB / name, newline="") as fh:
        header = next(csv.reader(fh))
    missing = [c for c in header if c not in D[name]]
    extra = [c for c in D[name] if c not in header]
    if missing or extra:
        raise SystemExit(f"{name}: no description for {missing}; no column for {extra}")
    rows += [(name, c, D[name][c]) for c in header]
with open(TAB / "Table_S0_additions.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["table", "column", "description"])
    w.writerows(rows)
print(len(rows), "columns described in", len(D), "tables")
