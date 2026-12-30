"""
a0 - Fetch the public score tables and reduce dbNSFP to one row per variant per gene.

Run from anywhere; it needs `tabix` and network access only when a raw file is missing.

  dbNSFP 5.3.1a (GRCh38), one tabix range query per gene        -> data/dbnsfp_<GENE>.tsv
  LoGoFunc genome-wide table (Zenodo 10126185), KCNQ4 range     -> data/kcnq4_logofunc_region.tsv
  UniProt P56696 feature table                                  -> data/P56696_uniprot.json

tabix is run from external/ and keeps the indices (.tbi) of the two remote files there.
Set DBNSFP_URL to your own link to dbNSFP5.3.1a_grch38.gz before a dbNSFP file is fetched.

Reduction (data/dbnsfp_canonical_six_genes.csv): for every variant, the entry of the gene's
MANE Select transcript is taken. AlphaMissense and ESM-1b are isoform specific, so only that
entry is used. REVEL and MutPred2 are one score per amino-acid change that dbNSFP lists
against older transcript models; where the MANE Select entry is empty, the first non-empty
entry among the same gene's transcripts is used and the row is flagged.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.join(BASE, "external")
DATA = os.path.join(BASE, "data")

DBNSFP = os.environ.get("DBNSFP_URL", "")  # your own link to dbNSFP5.3.1a_grch38.gz (dbnsfp.org, registration)
LOGOFUNC = "https://zenodo.org/records/10126185/files/LoGoFuncVotingEnsemble_preds_final.csv.gz"
REGIONS = {
    "KCNQ4": "1:40780000-40845000",
    "PIEZO1": "16:88715633-88749446",
    "TRPV4": "12:109783606-109814819",
    "TRPC6": "11:101453009-101583540",
    "PKD2": "4:88007685-88075744",
    "PIEZO2": "18:10671494-11066251",
}
FILES = {g: ("kcnq4_dbnsfp_region.tsv" if g == "KCNQ4" else f"dbnsfp_{g}.tsv") for g in REGIONS}

THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
         "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
         "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
USE = ["#chr", "pos(1-based)", "ref", "alt", "genename", "Ensembl_transcriptid", "VEP_canonical",
       "MANE", "HGVSp_VEP", "AlphaMissense_score", "ESM1b_score", "REVEL_score", "MutPred2_score",
       "PrimateAI_score", "CADD_phred", "clinvar_clnsig", "clinvar_review", "clinvar_id",
       "gnomAD4.1_joint_AF"]


def tabix(url, region, out):
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return
    if not url:
        raise RuntimeError("Set DBNSFP_URL to your own dbNSFP 5.3.1a link to fetch " + os.path.basename(out))
    r = subprocess.run(["tabix", url, region], capture_output=True, text=True, cwd=ROOT, timeout=600)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"tabix failed for {region}: {r.stderr[-300:]}")
    open(out, "w").write(r.stdout)


def fetch():
    os.makedirs(DATA, exist_ok=True)
    hdr = os.path.join(DATA, "dbnsfp_header.tsv")
    if not os.path.exists(hdr):
        r = subprocess.run(["tabix", "-H", DBNSFP], capture_output=True, text=True, cwd=ROOT, timeout=600)
        open(hdr, "w").write(r.stdout)
    for g, region in REGIONS.items():
        tabix(DBNSFP, region, os.path.join(DATA, FILES[g]))
    tabix(LOGOFUNC, REGIONS["KCNQ4"], os.path.join(DATA, "kcnq4_logofunc_region.tsv"))
    up = os.path.join(DATA, "P56696_uniprot.json")
    if not os.path.exists(up):
        with urllib.request.urlopen("https://rest.uniprot.org/uniprotkb/P56696.json", timeout=60) as f:
            open(up, "wb").write(f.read())


def one_letter(h):
    m = re.match(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$", str(h))
    if not m or m.group(1) not in THREE or m.group(3) not in THREE:
        return None
    return f"{THREE[m.group(1)]}{m.group(2)}{THREE[m.group(3)]}"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def at(value, i):
    p = str(value).split(";")
    return num(p[0]) if len(p) == 1 else (num(p[i]) if i < len(p) else np.nan)


def first_in_gene(value, idx):
    p = str(value).split(";")
    if len(p) == 1:
        return num(p[0])
    for i in idx:
        if i < len(p) and not np.isnan(num(p[i])):
            return num(p[i])
    return np.nan


def reduce():
    hdr = open(os.path.join(DATA, "dbnsfp_header.tsv")).read().rstrip("\n").split("\t")
    recs = []
    for gene in REGIONS:
        d = pd.read_csv(os.path.join(DATA, FILES[gene]), sep="\t", header=None, names=hdr,
                        usecols=USE, dtype=str)
        for r in d.itertuples(index=False):
            r = dict(zip(d.columns, r))
            genes = r["genename"].split(";")
            mane = str(r["MANE"]).split(";")
            idx = [i for i, g in enumerate(genes) if g == gene]
            sel = [i for i in idx if i < len(mane) and mane[i] == "Select"]
            if not sel:
                continue
            i = sel[0]
            hg = r["HGVSp_VEP"].split(";")
            v = one_letter(hg[i] if i < len(hg) else hg[0])
            if v is None:
                continue
            revel, mp2 = at(r["REVEL_score"], i), at(r["MutPred2_score"], i)
            fb_revel = np.isnan(revel)
            if fb_revel:
                revel = first_in_gene(r["REVEL_score"], idx)
            fb_mp2 = np.isnan(mp2)
            if fb_mp2:
                mp2 = first_in_gene(r["MutPred2_score"], idx)
            recs.append({
                "gene": gene, "key": f"{r['#chr']}_{r['pos(1-based)']}_{r['ref']}_{r['alt']}",
                "enst": r["Ensembl_transcriptid"].split(";")[i], "variant": v,
                "am": at(r["AlphaMissense_score"], i), "esm": at(r["ESM1b_score"], i),
                "revel": revel, "revel_from_other_transcript": bool(fb_revel and not np.isnan(revel)),
                "mp2": mp2, "mp2_from_other_transcript": bool(fb_mp2 and not np.isnan(mp2)),
                "pai": at(r["PrimateAI_score"], 0), "cadd": at(r["CADD_phred"], 0),
                "clnsig": r["clinvar_clnsig"], "clnrev": r["clinvar_review"], "clnid": r["clinvar_id"],
                "af": at(r["gnomAD4.1_joint_AF"], 0)})
    c = pd.DataFrame(recs)
    c.to_csv(os.path.join(DATA, "dbnsfp_canonical_six_genes.csv"), index=False)
    rep = c.groupby("gene").agg(rows=("key", "size"), transcript=("enst", "first"),
                                revel_fallback=("revel_from_other_transcript", "sum"),
                                revel_missing=("revel", lambda s: int(s.isna().sum())),
                                am_missing=("am", lambda s: int(s.isna().sum())))
    print(rep.to_string())
    json.dump({"regions": REGIONS, "dbnsfp": "dbNSFP 5.3.1a, GRCh38, academic release", "logofunc": LOGOFUNC,
               "rows": rep.rows.to_dict(), "transcript": rep.transcript.to_dict()},
              open(os.path.join(DATA, "a0_sources.json"), "w"), indent=1)


if __name__ == "__main__":
    fetch()
    reduce()
