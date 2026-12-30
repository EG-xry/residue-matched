#!/usr/bin/env python3
"""Observed pooled AUROC minus the value expected from position alone, with intervals.

    python3 b5_expected.py

The manuscript compares each observed pooled AUROC with the central 95% range of
50,000 label shuffles inside residues and counts the predictors outside that range.
This script reports the same contrast as an estimate: the observed AUROC across the
protein minus its exact expectation under the shuffle, with a residue bootstrap
interval, for every predictor, the substitution matrix and each class of the three
potassium channel assays. It uses the residue_matched package in ../software and
reads only the supplementary tables of the manuscript.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SUP = BASE.parent / "supplement"
sys.path.insert(0, str(BASE.parents[1]))
from residue_matched import ResiduePanel, blosum62_score  # noqa: E402

SEED, DRAWS = 20261223, 5000
PRED = ["AlphaMissense", "LoGoFunc", "REVEL", "MutPred2", "ESM-1b", "CADD", "PrimateAI"]


def table(frame, variant, columns):
    out = pd.DataFrame({name: frame[col] * sign for name, (col, sign) in columns.items()})
    out["BLOSUM62"] = blosum62_score(frame[variant].str[0].to_numpy(), frame[variant].str[-1].to_numpy())
    return out


q4 = pd.read_csv(SUP / "Table_S2_kcnq4_assay_variants.csv")
s4 = table(q4, "variant", {"AlphaMissense": ("alphamissense", 1), "REVEL": ("revel", 1), "MutPred2": ("mutpred2", 1),
                           "ESM-1b": ("esm1b_llr", -1), "CADD": ("cadd_phred", 1), "PrimateAI": ("primateai", 1)})
s4["LoGoFunc"] = 1 - q4.logofunc_neutral
c4 = q4.assay_class.to_numpy()

h2 = pd.read_csv(SUP / "Table_S10a_kcnh2_variants.csv")
sh = table(h2, "h2_variant", {"AlphaMissense": ("h2_alphamissense", 1), "REVEL": ("h2_revel", 1),
                              "MutPred2": ("h2_mutpred2", 1), "ESM-1b": ("h2_esm1b_llr", -1),
                              "CADD": ("h2_cadd_phred", 1), "PrimateAI": ("h2_primateai", 1)})
sh["LoGoFunc"] = 1 - h2.h2_logofunc_neutral
ch = h2.h2_current_bin.to_numpy()

q1 = pd.read_csv(SUP / "Table_S9a_kcnq1.csv", low_memory=False)
q1 = q1[q1.q1_snvs.notna()].reset_index(drop=True)
s1 = table(q1, "q1_mutation", {"AlphaMissense": ("q1_alphamissense", 1), "LoGoFunc": ("q1_logofunc_path", 1),
                               "REVEL": ("q1_revel", 1), "MutPred2": ("q1_mutpred2", 1),
                               "ESM-1b": ("q1_esm1b_neg_llr", 1), "CADD": ("q1_cadd_phred", 1),
                               "PrimateAI": ("q1_primateai", 1)})
c1 = q1.q1_assay_class.to_numpy()

JOBS = [
    ("KCNQ4 reduced", q4.position, s4, c4 == "current_reduced", c4 == "normal", np.arange(1, 696)),
    ("KCNQ4 enhanced", q4.position, s4, c4 == "current_enhanced", c4 == "normal", np.arange(1, 696)),
    ("KCNH2 low", h2.h2_position, sh, ch == "low", ch == "reference", None),
    ("KCNH2 high", h2.h2_position, sh, ch == "high", ch == "reference", None),
    ("KCNQ1 low", q1.q1_position, s1, np.isin(c1, ["low", "partial"]), c1 == "normal", None),
    ("KCNQ1 high", q1.q1_position, s1, c1 == "high", c1 == "normal", None),
]

rows, out = [], {"settings": {"seed": SEED, "bootstrap_draws": DRAWS}}
for label, positions, scores, altered, reference, universe in JOBS:
    panel = ResiduePanel(positions.to_numpy(), draws=DRAWS, seed=SEED, all_positions=universe)
    out[label] = {}
    for name in PRED + ["BLOSUM62"]:
        ladder = panel.ladder(scores[name].to_numpy(float), altered, reference)
        entry = {k: ladder[k].as_dict() for k in ("across", "expected", "across_minus_expected", "within")}
        out[label][name] = entry
        d = ladder["across_minus_expected"]
        rows.append({"comparison": label, "score": name, "across": ladder["across"].estimate,
                     "expected_from_position": ladder["expected"].estimate, "difference": d.estimate,
                     "difference_lower": d.lower, "difference_upper": d.upper,
                     "within": ladder["within"].estimate, "within_lower": ladder["within"].lower,
                     "within_upper": ladder["within"].upper, "eligible_residues": ladder["within"].counts["residues"]})
    seven = [out[label][p]["across_minus_expected"] for p in PRED]
    out[label]["seven_above_zero"] = int(sum(e["lower"] > 0 for e in seven))
    out[label]["seven_below_zero"] = int(sum(e["upper"] < 0 for e in seven))
    out[label]["seven_range"] = [float(min(e["estimate"] for e in seven)), float(max(e["estimate"] for e in seven))]
    print(label, out[label]["seven_above_zero"], out[label]["seven_below_zero"],
          [round(v, 3) for v in out[label]["seven_range"]], flush=True)

pd.DataFrame(rows).round(4).to_csv(BASE / "tables" / "Table_S19b_observed_minus_expected.csv", index=False)
json.dump(out, open(BASE / "results" / "channels_expected.json", "w"), indent=1)
