"""
a1 - Build one table of every assayed KCNQ4 missense variant.

One row per protein variant (4,085). Sources, all read from files in this repository:

  assay      external/zheng2022/KCNQ4_DMS.xlsx
             Zheng et al., Genome Research 32:1573 (2022), doi:10.1101/gr.276562.122.
             Dataset A: whole-cell current of each variant expressed alone, normalised to
             wild type at +40 mV. Dataset B: shift in half-activation voltage (dV1/2) for
             the variants with enough current to fit. Datasets C-F are the authors' own
             functional groups, used here as the class definitions so that no threshold
             is chosen by us; each sheet also gives the current and dV1/2 of the same
             variants co-expressed with wild type (columns co_*):
               C  current reduced                              (915)
               E  current enhanced                             (43)
               D  normal current, large rightward dV1/2        (153)
               F  normal current, large leftward dV1/2         (76)
             Dataset G: 29 synonymous variants, the assay's own noise reference.
  stability  external/gerasimavicius2023/kcnq4_subset.csv
             Gerasimavicius, Livesey & Marsh, Protein Sci 32:e4688 (2023). FoldX, Rosetta
             and Foldetta ddG on the single subunit (_sub) and on the complex (_comp).
  scores     external/alphafold_db/AF-P56696-F1-aa-substitutions.csv   AlphaMissense (AlphaFold DB)
             data/kcnq4_dbnsfp_region.tsv   dbNSFP 5.3.1a GRCh38, tabix 1:40780000-40845000
             data/kcnq4_logofunc_region.tsv LoGoFunc genome-wide table, same region
  clinical   Full KCNQ4[gene] query from ClinVar, 2026-12-12 (data/clinvar_kcnq4_*_2026-12-12.*),
             and the clinical panel (results/panel_label_audit.csv, written by a3)
  topology   data/P56696_uniprot.json (UniProt P56696 feature table)

Output: data/kcnq4_assay_table.csv, results/a1_join_report.json, supplement/Table_S7_clinvar_alleles.csv
Use --annotations-only to rejoin ClinVar to the saved assay table without the external workbook.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.join(BASE, "external")
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")

CANONICAL_ENST = "ENST00000347132"   # MANE Select, UniProt P56696 (695 aa)

THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
         "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
         "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
P3 = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")


def one_letter(v: str) -> str | None:
    m = P3.match(str(v).strip())
    if not m or m.group(1) not in THREE or m.group(3) not in THREE:
        return None
    return f"{THREE[m.group(1)]}{m.group(2)}{THREE[m.group(3)]}"


def read_sheet(xl, name, cols):
    d = xl.parse(name, header=None, skiprows=3).iloc[:, :len(cols)]
    d.columns = cols
    d["variant"] = d["v"].map(one_letter)
    return d.dropna(subset=["variant"]).drop(columns="v")


def load_assay():
    xl = pd.ExcelFile(os.path.join(ROOT, "zheng2022", "KCNQ4_DMS.xlsx"))
    a = read_sheet(xl, "Supplemental_Dataset_A", ["v", "current", "current_sem", "n_cells"])
    b = read_sheet(xl, "Supplemental_Dataset_B", ["v", "current_b", "current_sem_b", "dv", "dv_sem"])
    t = a.merge(b[["variant", "dv", "dv_sem"]], on="variant", how="left")
    co = ["v", "co_current", "co_current_sem", "co_n", "co_dv", "co_dv_sem"]
    groups = {"C": "current_reduced", "E": "current_enhanced",
              "D": "gating_right", "F": "gating_left"}
    t["assay_class"] = "normal"
    coexp = []
    for letter, label in groups.items():
        g = read_sheet(xl, f"Supplemental_Dataset_{letter}", co)
        t.loc[t.variant.isin(g.variant), "assay_class"] = label
        coexp.append(g)
    # the same sheets hold each altered variant measured again together with wild type
    coexp = pd.concat(coexp, ignore_index=True)
    for c in ["co_current", "co_current_sem", "co_n", "co_dv", "co_dv_sem"]:
        coexp[c] = pd.to_numeric(coexp[c], errors="coerce")
    assert not coexp.variant.duplicated().any()
    t = t.merge(coexp, on="variant", how="left")
    syn = xl.parse("Supplemental_Dataset_G", header=None, skiprows=3).iloc[:, :6]
    syn.columns = ["variant", "current", "current_sem", "n_cells", "dv", "dv_sem"]
    syn = syn[syn.variant.astype(str).str.startswith("p.")]
    syn.to_csv(os.path.join(DATA, "kcnq4_synonymous_controls.csv"), index=False)
    return t, syn


def load_stability():
    g = pd.read_csv(os.path.join(ROOT, "gerasimavicius2023", "kcnq4_subset.csv"))
    keep = ["Uniprot_variant", "PDB_chain_unique", "Structure_type", "FoldX_sub", "FoldX_comp",
            "Rosetta_sub", "Rosetta_comp", "Foldetta_sub", "Foldetta_comp", "DMS_score"]
    g = g[keep].rename(columns={"Uniprot_variant": "variant", "PDB_chain_unique": "structure",
                                "Structure_type": "structure_type"})
    return g


def load_alphamissense():
    am = pd.read_csv(os.path.join(ROOT, "alphafold_db", "AF-P56696-F1-aa-substitutions.csv"))
    return am.rename(columns={"protein_variant": "variant", "am_pathogenicity": "alphamissense"})[
        ["variant", "alphamissense"]]


def pick(value: str, idx: int):
    parts = str(value).split(";")
    if len(parts) == 1:
        x = parts[0]
    elif idx < len(parts):
        x = parts[idx]
    else:
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_dbnsfp():
    hdr = open(os.path.join(DATA, "dbnsfp_header.tsv")).read().rstrip("\n").split("\t")
    d = pd.read_csv(os.path.join(DATA, "kcnq4_dbnsfp_region.tsv"), sep="\t", header=None,
                    names=hdr, dtype=str, low_memory=False)
    rows = []
    for _, r in d.iterrows():
        tx = r["Ensembl_transcriptid"].split(";")
        if CANONICAL_ENST not in tx:
            continue
        i = tx.index(CANONICAL_ENST)
        hg = r["HGVSp_VEP"].split(";")
        v = one_letter(hg[i] if i < len(hg) else hg[0])
        if v is None:
            continue
        rows.append({
            "variant": v, "chrom": r["#chr"], "pos": int(r["pos(1-based)"]),
            "ref": r["ref"], "alt": r["alt"],
            "revel": pick(r["REVEL_score"], i),
            "mutpred2": pick(r["MutPred2_score"], i),
            "esm1b_llr": pick(r["ESM1b_score"], i),
            "alphamissense_dbnsfp": pick(r["AlphaMissense_score"], i),
            "primateai": pick(r["PrimateAI_score"], 0),
            "cadd_phred": pick(r["CADD_phred"], 0),
            "gnomad_af": pick(r["gnomAD4.1_joint_AF"], 0),
        })
    return pd.DataFrame(rows)


def load_logofunc():
    lg = pd.read_csv(os.path.join(DATA, "kcnq4_logofunc_region.tsv"), sep="\t", header=None,
                     names=["chrom", "pos", "ref", "alt", "id", "logofunc_call",
                            "logofunc_neutral", "logofunc_gof", "logofunc_lof"],
                     dtype={"chrom": str})
    return lg.drop(columns="id")


def topology():
    u = json.load(open(os.path.join(DATA, "P56696_uniprot.json")))
    seg = {}
    for f in u["features"]:
        if f["type"] not in ("Transmembrane", "Intramembrane", "Topological domain"):
            continue
        a, b = f["location"]["start"]["value"], f["location"]["end"]["value"]
        desc = f.get("description", "")
        m = re.search(r"Segment (S\d|H5)", desc)
        if m:
            name = "pore_helix" if m.group(1) == "H5" else m.group(1)
        else:
            name = None
        for p in range(a, b + 1):
            seg[p] = name
    # name the loops by the segments they join
    order = ["S1", "S2", "S3", "S4", "S5", "pore_helix", "S6"]
    bounds = {}
    for p, n in seg.items():
        if n:
            bounds.setdefault(n, [p, p])
            bounds[n][0] = min(bounds[n][0], p)
            bounds[n][1] = max(bounds[n][1], p)
    out = {}
    for p in range(1, u["sequence"]["length"] + 1):
        n = seg.get(p)
        if n:
            out[p] = n
        elif p < bounds["S1"][0]:
            out[p] = "N_terminus"
        elif p > bounds["S6"][1]:
            out[p] = "C_terminus"
        else:
            prev = max((s for s in order if bounds[s][1] < p), key=lambda s: bounds[s][1])
            nxt = min((s for s in order if bounds[s][0] > p), key=lambda s: bounds[s][0])
            out[p] = f"{prev}-{nxt}_linker"
    return out, bounds


def build_assay(report):
    t, syn = load_assay()
    report["assay_variants"] = int(len(t))
    report["assay_class_counts"] = t.assay_class.value_counts().to_dict()
    report["synonymous_controls"] = int(len(syn))

    t["wt"] = t.variant.str[0]
    t["mt"] = t.variant.str[-1]
    t["position"] = t.variant.str[1:-1].astype(int)

    g = load_stability()
    t = t.merge(g, on="variant", how="left", validate="one_to_one")
    report["with_foldx_sub"] = int(t.FoldX_sub.notna().sum())
    # the stability table carries the assay current with its sign flipped; check the join
    chk = t.dropna(subset=["DMS_score"])
    report["dms_score_equals_minus_current_maxabsdiff"] = float((chk.DMS_score + chk.current).abs().max())

    am = load_alphamissense()
    t = t.merge(am, on="variant", how="left", validate="one_to_one")
    report["with_alphamissense"] = int(t.alphamissense.notna().sum())

    db = load_dbnsfp()
    report["dbnsfp_rows_on_canonical_transcript"] = int(len(db))
    lg = load_logofunc()
    db = db.merge(lg, on=["chrom", "pos", "ref", "alt"], how="left", validate="one_to_one")
    report["dbnsfp_rows_with_logofunc"] = int(db.logofunc_gof.notna().sum())
    # a protein change can arise from more than one nucleotide change; average those
    num = ["revel", "mutpred2", "esm1b_llr", "alphamissense_dbnsfp", "primateai", "cadd_phred",
           "gnomad_af", "logofunc_neutral", "logofunc_gof", "logofunc_lof"]
    n_snv = db.groupby("variant").size()
    report["protein_variants_from_more_than_one_snv"] = int((n_snv > 1).sum())
    dbp = db.groupby("variant", as_index=False)[num].mean()
    dbp["n_snv"] = dbp.variant.map(n_snv)
    t = t.merge(dbp, on="variant", how="left")
    for c in ["revel", "mutpred2", "esm1b_llr", "primateai", "cadd_phred", "logofunc_gof"]:
        report[f"with_{c}"] = int(t[c].notna().sum())
    both = t.dropna(subset=["alphamissense", "alphamissense_dbnsfp"])
    report["alphamissense_two_sources_n"] = int(len(both))
    report["alphamissense_two_sources_maxabsdiff"] = float(
        (both.alphamissense - both.alphamissense_dbnsfp).abs().max())

    # LoGoFunc class call from the averaged probabilities
    probs = t[["logofunc_neutral", "logofunc_gof", "logofunc_lof"]]
    complete = probs.dropna()
    if (len(complete) != probs.notna().any(axis=1).sum() or
            not np.allclose(complete.sum(axis=1), 1, atol=1e-9, rtol=0) or
            not complete.eq(complete.max(axis=1), axis=0).sum(axis=1).eq(1).all()):
        raise ValueError("Incomplete or ambiguous LoGoFunc probability vectors")
    t["logofunc_call"] = complete.idxmax(axis=1).str.replace("logofunc_", "", regex=False)
    t["esm1b_abs_llr"] = t.esm1b_llr.abs()

    topo, bounds = topology()
    t["segment"] = t.position.map(topo)
    report["segment_bounds"] = bounds

    return t, db


def main():
    if __package__:
        from .clinvar_kcnq4 import annotate
    else:
        from clinvar_kcnq4 import annotate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-only", action="store_true")
    args = parser.parse_args()
    os.makedirs(RES, exist_ok=True)
    if args.annotations_only:
        # Preserve genomic IDs exactly, including columns with empty values or multiple IDs.
        t = pd.read_csv(os.path.join(DATA, "kcnq4_assay_table.csv"), float_precision="round_trip")
        db = load_dbnsfp()
        with open(os.path.join(RES, "a1_join_report.json")) as f:
            report = json.load(f)
        report = {key: val for key, val in report.items() if not key.startswith(("clinvar", "panel_kcnq4_"))}
    else:
        report = {}
        t, db = build_assay(report)
    panel = pd.read_csv(os.path.join(RES, "panel_label_audit.csv"), dtype=str)
    pk = panel[(panel.gene == "KCNQ4") & (panel.included == "True")]
    report["clinvar"] = annotate(t, db, pk, one_letter)
    report["panel_kcnq4_primary"] = int(len(pk))
    report["panel_kcnq4_assayed"] = int(t.in_panel.sum())

    t = t.sort_values(["position", "mt"]).reset_index(drop=True)
    t.to_csv(os.path.join(DATA, "kcnq4_assay_table.csv"), index=False)
    json.dump(report, open(os.path.join(RES, "a1_join_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
