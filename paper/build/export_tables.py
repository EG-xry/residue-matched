"""Export the supplementary tables that are assembled from several result files.

    python3 build/export_tables.py --analysis-inputs   Tables S2, S3, S6, S10a to S10d and S11
    python3 build/export_tables.py --columns           Table S0, the column dictionary

Run the first form after a1 to a7 and replication/current/current.py, and the second after
a8 and a9, when every table from S1 to S13b exists.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LATER = re.compile(r"Table_S(0_additions|1[4-9])")   # described in Table_S0_additions.csv
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H",
         "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
         "Tyr": "Y", "Val": "V"}
COLUMNS = json.load(open(os.path.join(HERE, "columns.json")))
import h2_tables
import across_channels
COLUMNS.update(json.load(open(os.path.join(HERE, "h2_columns.json"))))
TABLE_COLUMNS = json.loads((Path(HERE) / "analysis_columns.json").read_text())
PREDICTORS = ["AlphaMissense", "ESM-1b", "REVEL", "CADD", "MutPred2", "PrimateAI", "LoGoFunc"]


def current_results():
    folder = Path(BASE) / "replication/current"
    result = json.loads((folder / "summary.json").read_text())
    for r in pd.read_csv(folder / "kcnh2_auroc.csv").to_dict('records'):
        result.setdefault(r['rule'],{}).setdefault(r['scope'],{}).setdefault(r['contrast'],{})[r['score']] = r
    for r in pd.read_csv(folder / "kcnh2_differences.csv").to_dict('records'):
        result.setdefault('diff',{}).setdefault(r['scope'],{}).setdefault(r['contrast_a'],{})[r['score_a']] = r
    return result
SRC = {
    "H": current_results(),
    "Q": json.load(open(os.path.join(BASE, "results", "kcnq1.json"))),
    "C": json.load(open(os.path.join(BASE, "results", "controls.json"))),
    "K": json.load(open(os.path.join(BASE, "results", "kcnq4_numbers.json"))),
    "P": json.load(open(os.path.join(BASE, "results", "panel_numbers.json"))),
    "F": json.load(open(os.path.join(BASE, "results", "kcnq4_followup.json"))),
}


def export_analysis_inputs():
    """Produce the original tables needed before running the two secondary analyses."""
    sup = os.path.join(BASE, "supplement")
    os.makedirs(sup, exist_ok=True)
    t = pd.read_csv(os.path.join(BASE, "data", "kcnq4_assay_table.csv"))
    one = {v: k for k, v in THREE.items()}
    t["hgvs_protein"] = ["p." + one[w] + str(p_) + one[m_] for w, p_, m_ in zip(t.wt, t.position, t.mt)]
    t["transcript"] = "ENST00000347132"
    t["size_class"] = t.assay_class.where(t.assay_class != "current_reduced",
                                           ["loss_near_total" if c < 0.25 else "loss_partial" for c in t.current])
    keep = ["variant", "hgvs_protein", "transcript", "position", "segment", "assay_class", "size_class", "current",
            "current_sem", "n_cells", "dv", "dv_sem", "co_current", "co_current_sem", "co_n", "co_dv", "co_dv_sem",
            "structure", "structure_type", "FoldX_sub", "FoldX_comp", "Rosetta_sub", "Rosetta_comp",
            "Foldetta_sub", "Foldetta_comp", "alphamissense", "esm1b_llr", "revel", "cadd_phred", "mutpred2",
            "primateai", "logofunc_neutral", "logofunc_gof", "logofunc_lof", "logofunc_call", "clinvar", "clinvar_ids", "clinvar_other_ids", "clinvar_plp", "in_panel"]
    S2 = t[keep]
    assert len(t)==4085 and not t.variant.duplicated().any()
    assert t.clinvar_ids.notna().sum()==314 and t.clinvar_plp.sum()==32
    assert t.loc[t.assay_class.eq("normal"), "co_current"].isna().all()
    assert t[t.assay_class.eq("normal") & t.clinvar_plp].variant.tolist()==["L47P","F549L"]
    assert S2.loc[t.logofunc_call.notna(),"logofunc_call"].equals(
        t[["logofunc_neutral","logofunc_gof","logofunc_lof"]].dropna().idxmax(axis=1).str.replace("logofunc_", "",regex=False))
    assert t.set_index("variant").loc[["G287R","L249R","D272Y","S201C","A154T"],"co_current"].round(2).tolist()==[.47,.61,.75,.92,1.11]
    S2.to_csv(os.path.join(sup, "Table_S2_kcnq4_assay_variants.csv"), index=False)

    au = pd.read_csv(os.path.join(BASE, "results", "kcnq4_auroc.csv")).drop(columns=["column"])
    K = SRC["K"]
    extra = []
    for score, d in K["auroc_within_segment"].items():
        for contrast, v in d.items():
            extra.append({"set": "within_segment", "score": score, "contrast": contrast, **v})
    for thr in ("15", "20"):
        sw = K["sweep"][thr]
        for score, d in sw["scores"].items():
            for contrast, v in d.items():
                extra.append({"set": f"shift_at_least_{thr}_mV", "score": score, "contrast": contrast,
                              **v})
    fu = pd.read_csv(os.path.join(BASE, "results", "kcnq4_followup_auroc.csv"))
    fu = fu[fu["set"] != "shift_ge15"]          # the same estimates as shift_at_least_15_mV above
    S3 = pd.concat([au, pd.DataFrame(extra), fu], ignore_index=True)
    assert S3[["n_pos", "n_neg", "auroc", "lo", "hi"]].notna().all().all(), "Table S3 has an empty cell"
    S3 = S3[["set", "score", "contrast", "n_pos", "n_neg", "auroc", "lo", "hi"] +
            [c for c in S3.columns if c not in ("set", "score", "contrast", "n_pos", "n_neg", "auroc", "lo", "hi")]]
    S3.to_csv(os.path.join(sup, "Table_S3_kcnq4_auroc.csv"), index=False)

    # Table S6: what a score at or above a threshold is worth in the assay
    rows = []
    for method in ("AlphaMissense", "REVEL"):
        for level, c in SRC["F"]["calibration"][method].items():
            rows.append({"method": method, "threshold": c["cut"], "level": level, "variants_at_or_above": c["flagged"],
                         "of_which_normal": c["flagged_normal"], "pct_normal": c["pct_flagged_normal"],
                         "likelihood_ratio_altered": c["lr_positive"],
                         **{f"pct_of_{k}": v for k, v in c["pct_by_class"].items()},
                         **{f"n_of_{k}": v for k, v in c["n_by_class"].items()}})
    S6 = pd.DataFrame(rows)
    S6.to_csv(os.path.join(sup, "Table_S6_score_thresholds.csv"), index=False)

    h2_tables.export(BASE)
    across_channels.export(BASE, SRC, PREDICTORS)


def column_dictionary():
    """Use table-specific definitions where a shared heading has a different meaning."""
    sup = Path(BASE) / "supplement"
    tables = {p.name: pd.read_csv(p, nrows=0).columns for p in sorted(sup.glob("Table_S*.csv"))
              if p.name != "Table_S0_columns.csv" and not LATER.match(p.name)}
    missing = set(TABLE_COLUMNS) - tables.keys()
    if missing:
        raise ValueError(f"Missing supplementary tables: {sorted(missing)}")
    rows = []
    for name, cols in tables.items():
        labels = TABLE_COLUMNS.get(name, COLUMNS)
        if name in TABLE_COLUMNS and set(cols) != set(labels):
            raise ValueError(f"Columns disagree with {name}: {sorted(set(cols) ^ set(labels))}")
        for col in cols:
            if not labels.get(col):
                raise ValueError(f"Missing supplementary column description: {name} {col}")
            rows.append({"table": name, "column": col, "description": labels[col]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--analysis-inputs", action="store_true")
    parser.add_argument("--columns", action="store_true")
    args = parser.parse_args()
    if not (args.analysis_inputs or args.columns):
        parser.error("choose --analysis-inputs or --columns")
    if args.analysis_inputs:
        export_analysis_inputs()
    if args.columns:
        column_dictionary().to_csv(Path(BASE) / "supplement/Table_S0_columns.csv", index=False)
