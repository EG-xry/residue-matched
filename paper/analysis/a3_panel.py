"""
a3 - Every number in the six-gene clinical panel section of the manuscript.

The cohort (128 variants) and the tests are those of the panel as first reported; their
functions are imported from panel_methods.py (as s8) and reused. Differences from s8:

  1. SCORE CORRECTION. Six methods are re-read from dbNSFP 5.3.1a at the MANE Select
     transcript of each gene (data/dbnsfp_canonical_six_genes.csv), because the per-gene
     tables used by s8 carried
       - AlphaMissense averaged over protein isoforms in PIEZO2, TRPC6, PKD2 and KCNQ4;
       - the REVEL score of an overlapping gene for PIEZO1 p.Arg2456Cys (0.216 for 0.837);
       - ESM-1b values from a second source in PIEZO2, TRPC6 and KCNQ4.
     Calls are then re-derived from the corrected scores with the thresholds s8 states.
     We retain EVE and recalculate calls for V2P and LoGoFunc from stored scores.
     The LoGoFunc predictor used in all pathogenicity rankings is 1 - P(neutral).
  2. ADDITIONS. Per-gene specificity and threshold-free AUROC, LoGoFunc class calls,
     per-gene error contrasts with variant-level tests, intervals on the within-gene
     stability difference, and two robustness checks on the score-ddG coupling.
  3. LABELS. The mechanism labels of s8 came from keyword dictionaries that matched any
     condition containing "arthrogryposis" as gain of function in PIEZO2, among other
     defects. Every label is assigned again here from the ClinVar record of the variant
     (data/clinvar_panel_esummary_2026-12-08.json) and the disorder table DISORDERS below.
     A variant keeps its place when the record is still pathogenic or likely pathogenic
     and names disorders of one mechanism only. results/panel_label_audit.csv lists every
     variant of the earlier panel with its record, old label, new label and reason.
  4. SENSITIVITY. Keep the original 101 records as a historical sample and vary
     the handling of disputed mechanisms and duplicated protein changes in S4c.

Output: results/panel_numbers.json and results/panel_*.csv, supplement/Table_S1, S4 and S5
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.join(BASE, "external")
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
SUP = os.path.join(BASE, "supplement")
sys.path.insert(0, HERE)
import panel_methods as s8  # noqa: E402

# Use PrimateAI 2018, negative (not absolute) ESM log likelihood and a
# consistent damage ranking for LoGoFunc. Keep raw class probabilities too.
LOGO = ["LoGoFunc_GOF", "LoGoFunc_LOF", "LoGoFunc_neutral"]
s8.METHODS = [("PrimateAI" if name == "PrimateAI-3D" else name, call,
               "logo_damage" if name == "LoGoFunc" else sc, "id" if name == "ESM-1b" else tf)
              for name, call, sc, tf in s8.METHODS]

SEED = 20261208
N_BOOT = 10000
GENES = s8.GENES
MIXED = ["PIEZO1", "PIEZO2"]          # reset in main() to the genes that hold both labels
NAMES = [m[0] for m in s8.METHODS]
CALL = {m[0]: m[1] for m in s8.METHODS}
SCORE = {m[0]: m[2] for m in s8.METHODS}
EXPORT_SCORES = [SCORE[m] for m in NAMES if m != "LoGoFunc"] + LOGO

# V2P reference code, scripts/predict.py, commit 24ebefd40c05277d02cf738b54dbe30e351f61fc.
V2P_CUTOFF = 0.3985216152439556
# Lower bounds (neutral, GoF, LoF), Stein et al. 2023, Table S7. The table
# substitutes class-wide limits where the gene has few training examples.
# The margin and fallback for TRPC6 belong to this panel's historical rule.
CLASS_LIMITS = (0., .380805353222703, .261151220975808)
LOGO_LIMITS = {
    "KCNQ4": CLASS_LIMITS, "PIEZO2": CLASS_LIMITS, "PKD2": CLASS_LIMITS,
    "PIEZO1": (0., .600479530550086, .261151220975808),
    "TRPV4": (0., .877358927091932, .261151220975808),
    "TRPC6": (.55, .70, .70),
}
LOGO_MARGIN = .05


def logo_calls(d):
    """Highest probability class, with no abstention or pathogenicity cutoff."""
    p = d[LOGO].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(p.to_numpy()).all() or (p < 0).any().any()
            or not np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
            or not p.eq(p.max(axis=1), axis=0).sum(axis=1).eq(1).all()):
        raise ValueError("Invalid or tied LoGoFunc class probabilities")
    return p.idxmax(axis=1).str.replace("LoGoFunc_", "", regex=False).str.lower()


def logo_pathogenicity(d):
    """Reproduce the panel's separate adapted triage rule from raw probabilities."""
    calls = logo_calls(d)
    limits = np.asarray([LOGO_LIMITS[g] for g in d.gene])
    n, g, l = (d[c].to_numpy(float) for c in ["LoGoFunc_neutral", "LoGoFunc_GOF", "LoGoFunc_LOF"])
    benign = calls.eq("neutral") & (n >= limits[:, 0])
    disease = ((calls.eq("gof") & (g >= limits[:, 1]) & (g - n >= LOGO_MARGIN))
               | (calls.eq("lof") & (l >= limits[:, 2]) & (l - n >= LOGO_MARGIN)))
    return np.select([benign, disease], ["benign", "pathogenic"], default="ambiguous")

# dbNSFP column -> (s8 score column, s8 call column, rule)
def c_am(s): return np.where(s >= 0.564, "pathogenic", np.where(s < 0.34, "benign", "ambiguous"))
def c_esm(s): return np.where(s > 8, "pathogenic", np.where(s >= 7, "ambiguous", "benign"))
def c_rev(s): return np.where(s >= 0.644, "pathogenic", np.where(s <= 0.290, "benign", "ambiguous"))
def c_pai(s): return np.where(s > 0.80, "pathogenic", np.where(s < 0.50, "benign", "ambiguous"))
def c_mp2(s): return np.where(s > 0.68, "pathogenic", np.where(s < 0.50, "benign", "ambiguous"))
def c_cadd(s): return np.where(s > 15, "pathogenic", np.where(s == 15, "ambiguous", "benign"))
FIX = {
    "AlphaMissense": ("am", c_am), "ESM-1b": ("esm_neg", c_esm), "REVEL": ("revel", c_rev),
    "PrimateAI": ("pai", c_pai), "MutPred2": ("mp2", c_mp2), "CADD": ("cadd", c_cadd),
}

# ---------------------------------------------------------------- mechanism labels
RETRIEVED = "2026-12-08"
PLP = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
# gene -> ClinVar condition name -> (mechanism, inheritance, basis, PubMed identifiers)
DISORDERS = {
    "TRPV4": {
        "Metatropic dysplasia": ("GoF", "dominant", "increased channel activity", "19232556"),
        "Spondylometaphyseal dysplasia, Kozlowski type": ("GoF", "dominant", "increased channel activity", "19232556"),
        "Brachyrachia (short spine dysplasia)": ("GoF", "dominant", "increased channel activity", "18587396"),
        "Spondyloepimetaphyseal dysplasia, Maroteaux type": ("GoF", "dominant", "allelic skeletal dysplasia", "20503319; 19232556"),
        "Parastremmatic dwarfism": ("GoF", "dominant", "allelic skeletal dysplasia", "20503319; 19232556"),
        "Charcot-Marie-Tooth disease axonal type 2C": ("GoF", "dominant", "increased channel activity; one report of reduced activity (20037588)", "20037586; 20037587"),
        "Charcot-Marie-Tooth disease": ("GoF", "dominant", "taken as type 2C", "20037586; 20037587"),
        "TRPV4-Related Hereditary Motor And Sensory Neuropathy": ("GoF", "dominant", "taken as type 2C", "20037586; 20037587"),
        "Scapuloperoneal spinal muscular atrophy": ("GoF", "dominant", "increased channel activity; one report of reduced activity (20037588)", "20037587"),
        "Neuronopathy, distal hereditary motor, autosomal dominant 8": ("GoF", "dominant", "increased channel activity; one report of reduced activity (20037588)", "20037586"),
        "Avascular necrosis of femoral head, primary, 2": ("GoF", "dominant", "increased channel activity", "27330106"),
        "Familial digital arthropathy-brachydactyly": ("LoF", "dominant", "reduced channel activity", "21964574"),
    },
    "TRPC6": {
        "Focal segmental glomerulosclerosis 2": ("GoF", "dominant", "increased channel activity", "15879175; 15924139"),
    },
    "PIEZO2": {
        "Arthrogryposis- oculomotor limitation-electroretinal anomalies syndrome": ("GoF", "dominant", "slowed inactivation (distal arthrogryposis type 5)", "23487782"),
        "Gordon syndrome": ("GoF", "dominant", "allelic with distal arthrogryposis type 5", "24726473"),
        "Marden-Walker syndrome": ("GoF", "dominant", "allelic with distal arthrogryposis type 5", "24726473"),
        "Arthrogryposis, distal, with impaired proprioception and touch": ("LoF", "recessive", "inactivating variants", "27653382"),
        "Autosomal dominant and autosomal recessive PIEZO2-related disorders": ("both", "dominant and recessive", "names disorders of both mechanisms", "24726473; 27653382"),
    },
    "PIEZO1": {
        "Dehydrated hereditary stomatocytosis with or without pseudohyperkalemia and/or perinatal edema": ("GoF", "dominant", "slowed inactivation", "22529292; 23695678"),
        "Lymphatic malformation 6": ("LoF", "recessive", "reduced channel activity or abundance", "26333996; 26387913"),
    },
    "KCNQ4": {
        "Autosomal dominant nonsyndromic hearing loss 2A": ("LoF", "dominant", "reduced current, often dominant negative", "10025409"),
        "Nonsyndromic genetic hearing loss": ("LoF", "dominant", "taken as hearing loss 2A", "10025409"),
        "Rare genetic deafness": ("LoF", "dominant", "taken as hearing loss 2A", "10025409"),
    },
    "PKD2": {
        "Polycystic kidney disease 2": ("LoF", "dominant", "inactivation of the gene", "8650545; 9568711"),
        "Autosomal dominant polycystic kidney disease": ("LoF", "dominant", "inactivation of the gene", "8650545; 9568711"),
        "Polycystic kidney disease, adult type": ("LoF", "dominant", "inactivation of the gene", "8650545; 9568711"),
    },
}
# variants taken from the primary literature, with no ClinVar record: (mechanism, disorder, PubMed id)
LITERATURE = {
    ("PIEZO1", "16_88715805_G_A"): ("LoF", "Generalised lymphatic dysplasia (lymphatic malformation 6)", "26333996"),
    ("PIEZO1", "16_88720148_C_G"): ("LoF", "Generalised lymphatic dysplasia (lymphatic malformation 6)", "26387913"),
}
# a functional study of the variant reports the mechanism opposite to that of its disorder
CONTRADICTED = {("TRPC6", "1344650"): "26892346"}
# Endpoint-specific evidence. These flags do not change the historical sample.
DISPUTED = {
    ("TRPC6", "R895L"): "Delayed inactivation without increased peak current (PMID 40409549)",
    ("TRPC6", "R895C"): "Delayed inactivation without increased peak current (PMID 40409549)",
    ("TRPV4", "R271P"): "Elevated basal calcium with little response to hypotonic stimulation (PMID 39021275)",
}


def relabel(P0, *, disorder_only=False):
    """Assign every mechanism label again. Returns (kept variants, audit of all variants)."""
    rec = json.load(open(os.path.join(DATA, f"clinvar_panel_esummary_{RETRIEVED}.json")))["records"]
    rows = []
    for r in P0.itertuples():
        key = (r.gene, r.id)
        a = {"gene": r.gene, "id": r.id, "protein_change": r.protein_change, "label_before": r.mechanism_label,
             "clinvar_title": "", "clinvar_classification": "", "clinvar_review_status": "",
             "clinvar_conditions": "", "disorders_with_mechanism": "", "label": "", "included": False,
             "reason": "", "source_pubmed": "",
             "endpoint_note": DISPUTED.get((r.gene, r.protein_change), "")}
        if key in LITERATURE:
            mech, dis, pm = LITERATURE[key]
            a.update({"clinvar_conditions": "no ClinVar record", "disorders_with_mechanism": dis, "label": mech,
                      "included": True, "reason": "taken from the primary literature", "source_pubmed": pm})
            rows.append(a)
            continue
        g = rec[r.id].get("germline_classification", {})
        traits = sorted({t.get("trait_name") for t in g.get("trait_set", []) if t.get("trait_name")})
        named = {t: DISORDERS[r.gene][t] for t in traits if t in DISORDERS[r.gene]}
        mechs = sorted({m_ for v in named.values() for m_ in (("GoF", "LoF") if v[0] == "both" else (v[0],))})
        a.update({"clinvar_title": rec[r.id].get("title", ""), "clinvar_classification": g.get("description", ""),
                  "clinvar_review_status": g.get("review_status", ""), "clinvar_conditions": " | ".join(traits),
                  "disorders_with_mechanism": " | ".join(f"{t} ({v[0]})" for t, v in named.items()),
                  "source_pubmed": "; ".join(sorted({x.strip() for v in named.values() for x in v[3].split(";")}))})
        if g.get("description") not in PLP:
            a["reason"] = "no longer pathogenic or likely pathogenic in ClinVar"
        elif not mechs:
            a["reason"] = "names no disorder with an assigned mechanism"
        elif len(mechs) > 1:
            a["reason"] = "names disorders of both mechanisms"
        elif key in CONTRADICTED and not disorder_only:
            a["reason"] = "a functional study reports the opposite mechanism"
            a["source_pubmed"] = CONTRADICTED[key]
        else:
            a.update({"label": mechs[0], "included": True,
                      "reason": "relabelled" if mechs[0] != r.mechanism_label else "unchanged"})
        rows.append(a)
    audit = pd.DataFrame(rows)
    keep = audit[audit.included].set_index(["gene", "id"]).label
    P = P0.set_index(["gene", "id"]).loc[keep.index].reset_index()
    P["mechanism_label"] = keep.values
    return P, audit


def majority(d):
    """In-sample label benchmark, with ties assigned GoF."""
    counts = d.groupby(["gene", "mechanism_label"]).size().unstack(fill_value=0)
    return counts.GoF.ge(counts.LoF).map({True: "GoF", False: "LoF"})


def sensitivity(historical, disorder):
    """Vary one selection rule at a time without refitting any predictor."""
    keep = [(g, change) not in DISPUTED for g, change in zip(disorder.gene, disorder.protein_change)]
    by_protein = historical.groupby(["gene", "protein_change"], as_index=False)
    if not by_protein.mechanism_label.nunique().mechanism_label.eq(1).all():
        raise ValueError("Cannot collapse protein substitutions with conflicting mechanism labels")
    collapsed = by_protein.agg({"mechanism_label": "first", **{key: "mean" for key in LOGO}})
    out = {}
    for rule, d, note in [
        ("historical", historical, "Original panel, one row per allele"),
        ("disorder_only", disorder, "Apply the disorder rule uniformly, including TRPC6 R895L as GoF"),
        ("omit_disputed", disorder.loc[keep], "Withhold TRPC6 R895L and R895C plus TRPV4 R271P"),
        ("unique_protein", collapsed, "Average probabilities by protein substitution in the original panel before calling the class")
    ]:
        label = d.mechanism_label
        pred = logo_calls(d)
        mixed = d.groupby("gene").mechanism_label.transform("nunique").eq(2)
        loss = mixed & label.eq("LoF")
        out[rule] = {
            "n": len(d), "n_gof": int(label.eq("GoF").sum()), "n_lof": int(label.eq("LoF").sum()),
            "mixed_lof": int(loss.sum()), "mixed_lof_correct": int((loss & pred.eq("lof")).sum()),
            "logofunc_correct": int(pred.eq(label.str.lower()).sum()),
            "gene_majority_correct": int(d.gene.map(majority(d)).eq(label).sum()),
            "panel_note": note
        }
    return out


def within_gene(df, genes):
    """Exact test of GoF against LoF by each score within each gene that holds both labels."""
    rows = []
    for gene in genes:
        g = df[df.gene == gene]
        for name, _, sc, t in s8.METHODS:
            s_ = g.dropna(subset=[sc])
            gof = s8.tf(s_[s_.mechanism_label == "GoF"][sc].astype(float).values, t)
            lof = s8.tf(s_[s_.mechanism_label == "LoF"][sc].astype(float).values, t)
            p, tot = s8.exact_auc_p(gof, lof)
            # Ties can allow the most extreme separation at only one end
            # of the permutation distribution. Count its mass directly.
            rank = stats.rankdata(np.r_[gof, lof])
            k = min(len(gof), len(lof))
            center = k*(len(rank)+1)/2
            distances = np.array([abs(rank[list(ix)].sum()-center)
                                  for ix in itertools.combinations(range(len(rank)), k)])
            assert len(distances) == tot
            minimum = float(np.mean(distances == distances.max()))
            rows.append(dict(gene=gene, method=name, n_gof=len(gof), n_lof=len(lof), auroc=s8.auc(gof, lof),
                             p_exact=p, n_assignments=tot, min_achievable_p=minimum))
    out = pd.DataFrame(rows)
    out["q_bh"] = s8.bh(out.p_exact)
    return out


def correct(df, canon, log, label):
    """Update the dbNSFP scores and rederive V2P and LoGoFunc calls."""
    d = df.merge(canon, on=["gene", "key"], how="left", validate="m:1")
    d["esm_neg"] = -d["esm"]
    for name, (src, rule) in FIX.items():
        sc, cl = SCORE[name], CALL[name]
        old_s = pd.to_numeric(d[sc], errors="coerce")
        old_c = d[cl].fillna("unknown").str.lower()
        new_s = d[src]
        if name == "ESM-1b":
            old_s = old_s.abs()
        new_c = pd.Series(np.where(new_s.isna(), "unknown", rule(new_s.values)), index=d.index)
        both = old_s.notna() & new_s.notna()
        ch = both & (old_c != new_c)
        log.append({"set": label, "method": name, "n": int(both.sum()),
                    "score_differs": int((both & ((old_s - new_s).abs() > 1e-3)).sum()),
                    "call_changes": int(ch.sum()),
                    "changed": [f"{r.gene} {r.protein_change} {o}->{n_}" for r, o, n_ in
                                zip(d[ch].itertuples(), old_c[ch], new_c[ch])]})
        d[sc] = new_s
        d[cl] = new_c
    for name, calls in [
        ("V2P", np.where(d.v2p_pathogenic.isna(), "unknown",
                         np.where(d.v2p_pathogenic >= V2P_CUTOFF, "pathogenic", "benign"))),
        ("LoGoFunc", logo_pathogenicity(d))
    ]:
        old = d[CALL[name]].fillna("unknown").str.lower()
        changed = old != calls
        log.append({"set": label, "method": name, "n": int((calls != "unknown").sum()),
                    "score_differs": 0, "call_changes": int(changed.sum()),
                    "changed": [f"{r.gene} {r.protein_change} {o}->{c}"
                                for r, o, c in zip(d[changed].itertuples(), old[changed], calls[changed])]})
        d[CALL[name]] = calls
    return d


def auc(pos, neg):
    return s8.auc(np.asarray(pos, float), np.asarray(neg, float))


def boot_strat(rng, groups, fn, n=N_BOOT):
    """Resample variants within each group (list of index arrays); fn(list of arrays) -> stat."""
    vals = np.empty(n)
    for b in range(n):
        vals[b] = fn([g[rng.integers(0, len(g), len(g))] for g in groups])
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main():
    os.makedirs(SUP, exist_ok=True)
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "n_boot": N_BOOT}
    canon = pd.read_csv(os.path.join(DATA, "dbnsfp_canonical_six_genes.csv"))
    canon = canon.drop_duplicates(["gene", "key"])[["gene", "key", "am", "esm", "revel", "mp2", "pai",
                                                    "cadd", "clnsig", "clnrev", "af"]]

    core, extp, bj = s8.load()
    bj["logo_damage"] = 1 - pd.to_numeric(bj.LoGoFunc_neutral, errors="coerce")
    allv, benign = s8.build(core, extp, bj)
    # s8 retains the score column used by tests, here logo_damage. Recover
    # P(GoF) explicitly for the separate three-class assignment.
    keys = bj[["gene", "id", "v2p_id", "LoGoFunc_GOF"]].drop_duplicates(["gene", "id"])
    P0 = allv[allv.primary].merge(keys, on=["gene", "id"], how="left", validate="1:1")
    P0["key"] = P0.genomic.fillna(P0.v2p_id)
    # Preserve the probabilities for *all* candidates so S4c can be audited
    # directly from S4b even when an allele fell outside the original panel.
    candidate_predictions = P0[["gene", "id", *LOGO]].copy()
    candidate_predictions["logofunc_class_call"] = logo_calls(P0)
    n_before = int(len(P0))
    before = P0.groupby(["gene", "mechanism_label"]).size().unstack(fill_value=0)
    disorder_only, _ = relabel(P0, disorder_only=True)
    P0, audit = relabel(P0)
    audit.to_csv(os.path.join(RES, "panel_label_audit.csv"), index=False)
    global MIXED
    MIXED = [g for g in GENES if set(P0[P0.gene == g].mechanism_label) == {"GoF", "LoF"}]
    Bn0 = benign[benign.gene.isin(["PIEZO1", "TRPV4"])].copy()
    Bn0["key"] = Bn0.v2p_id

    log = []
    P = correct(P0, canon, log, "primary")
    Bn = correct(Bn0, canon, log, "benign")
    out["score_correction"] = log
    out["panel_thresholds"] = {"v2p": V2P_CUTOFF, "class_limits_neutral_gof_lof": LOGO_LIMITS,
                               "effect_margin": LOGO_MARGIN, "fallback_gene": "TRPC6"}
    out["sensitivity"] = sensitivity(P, disorder_only)
    out["unmatched_to_dbnsfp"] = {"primary": int(P.am.isna().sum()), "benign": int(Bn.am.isna().sum())}
    P["pos"] = P.protein_change.str.extract(r"(\d+)").astype(int)

    # ------------------------------------------------------------ cohort
    t1 = P.groupby(["gene", "mechanism_label"]).size().unstack(fill_value=0).reindex(GENES)
    out["cohort"] = {"n": int(len(P)), "gof": int((P.mechanism_label == "GoF").sum()),
                     "lof": int((P.mechanism_label == "LoF").sum()),
                     "by_gene": {g: {"gof": int(t1.loc[g].get("GoF", 0)), "lof": int(t1.loc[g].get("LoF", 0)),
                                     "n": int(t1.loc[g].sum()),
                                     "residues": int(P[P.gene == g].pos.nunique())} for g in GENES},
                     "residues": int(P.groupby(["gene", "pos"]).ngroups),
                     "with_ddg": int(P.ddg.notna().sum()),
                     "benign": {g: int((Bn.gene == g).sum()) for g in ["PIEZO1", "TRPV4"]},
                     "clinvar_plp_in_dbnsfp": int(P.clnsig.fillna("").str.contains("athogenic").sum()),
                     "no_clinvar_id": P[~P.id.str.fullmatch(r"\d+")].apply(
                         lambda r: f"{r.gene} {r.protein_change}", axis=1).tolist()}
    left = audit[~audit.included]
    out["labels"] = {
        "n_before": n_before, "n_after": int(len(P)), "n_left_out": int(len(left)),
        "n_relabelled": int((audit.reason == "relabelled").sum()),
        "relabelled": {g: audit[(audit.reason == "relabelled") & (audit.gene == g)].protein_change.tolist()
                       for g in GENES if ((audit.reason == "relabelled") & (audit.gene == g)).any()},
        "left_out_by_reason": {k: int(v) for k, v in left.reason.value_counts().items()},
        "left_out": {k: [f"{r.gene} {r.protein_change}" for r in d.itertuples()] for k, d in left.groupby("reason")},
        "left_out_by_gene": {g: int((left.gene == g).sum()) for g in GENES},
        "before_by_gene": {g: {"gof": int(before.loc[g].get("GoF", 0)), "lof": int(before.loc[g].get("LoF", 0))}
                           for g in GENES},
        "mixed_genes": MIXED,
        "mixed_n": int(P.gene.isin(MIXED).sum()),
        "mixed_gof": int((P.gene.isin(MIXED) & (P.mechanism_label == "GoF")).sum()),
        "mixed_lof": int((P.gene.isin(MIXED) & (P.mechanism_label == "LoF")).sum()),
        "review_status": {k: int(v) for k, v in
                          audit[audit.included].clinvar_review_status.replace("", "no ClinVar record").value_counts().items()},
    }

    # ------------------------------------------------------------ pathogenicity
    f1 = s8.fnr_table(P, ["gene"])
    f1.to_csv(os.path.join(RES, "panel_fnr_by_gene.csv"), index=False)
    piv = f1.pivot(index="method", columns="gene", values="fnr")[GENES]
    out["fnr"] = {m: {g: float(piv.loc[m, g]) for g in GENES} for m in NAMES}
    out["fnr_mean"] = {m: float(piv.loc[m].mean()) for m in NAMES}
    out["coverage"] = {m: float(P[CALL[m]].ne("unknown").mean()) for m in NAMES}

    rows = []
    for g in ["PIEZO1", "TRPV4"]:
        p, b = P[P.gene == g], Bn[Bn.gene == g]
        for m in NAMES:
            cp, cb = p[CALL[m]].fillna("unknown").str.lower(), b[CALL[m]].fillna("unknown").str.lower()
            hp, hb = cp != "unknown", cb != "unknown"
            sens = 100 * (cp[hp] == "pathogenic").mean()
            spec = 100 * (cb[hb] == "benign").mean()
            sc = SCORE[m]
            xp, xb = pd.to_numeric(p[sc], errors="coerce"), pd.to_numeric(b[sc], errors="coerce")
            xp, xb = xp.dropna().values, xb.dropna().values
            a = auc(xp, xb)
            lo, hi = boot_strat(rng, [np.arange(len(xp)), np.arange(len(xb))],
                                lambda ix: auc(xp[ix[0]], xb[ix[1]]), n=2000)
            rows.append({"gene": g, "method": m, "n_pathogenic": int(hp.sum()), "n_benign": int(hb.sum()),
                         "sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2,
                         "auroc": a, "auroc_lo": lo, "auroc_hi": hi})
    sp = pd.DataFrame(rows)
    sp.to_csv(os.path.join(RES, "panel_specificity_by_gene.csv"), index=False)
    out["pathogenicity"] = {g: {r.method: {k: (float(getattr(r, k)) if k not in ("n_pathogenic", "n_benign")
                                               else int(getattr(r, k)))
                                           for k in ["n_pathogenic", "n_benign", "sensitivity", "specificity",
                                                     "balanced_accuracy", "auroc", "auroc_lo", "auroc_hi"]}
                                for r in sp[sp.gene == g].itertuples()} for g in ["PIEZO1", "TRPV4"]}

    # ------------------------------------------------------------ within-gene mechanism AUROC
    wg = within_gene(P, MIXED)
    wg.to_csv(os.path.join(RES, "panel_within_gene.csv"), index=False)
    out["within_gene"] = {g: {r.method: {"auroc": float(r.auroc), "p": float(r.p_exact), "q": float(r.q_bh),
                                         "n_gof": int(r.n_gof), "n_lof": int(r.n_lof)}
                              for r in wg[wg.gene == g].itertuples()} for g in MIXED}
    out["within_gene_best_q"] = float(wg.q_bh.min())
    out["within_gene_best_p"] = float(wg.p_exact.min())
    out["within_gene_min_achievable_p"] = {g: float(wg[wg.gene == g].min_achievable_p.min()) for g in MIXED}
    best = wg.sort_values("p_exact").iloc[0]
    out["within_gene_best"] = {"gene": best.gene, "method": best.method, "auroc": float(best.auroc),
                               "p": float(best.p_exact), "q": float(best.q_bh),
                               "n_gof": int(best.n_gof), "n_lof": int(best.n_lof)}
    out["within_gene_n_tests"] = int(len(wg))
    for g in MIXED:
        w = wg[wg.gene == g].sort_values("auroc", ascending=False).iloc[0]
        out[f"within_gene_top_{g}"] = {"method": w.method, "auroc": float(w.auroc), "p": float(w.p_exact)}

    # ------------------------------------------------------------ error contrast
    de = s8.delta_error(P)
    de.to_csv(os.path.join(RES, "panel_delta_error.csv"), index=False)
    v = de.set_index("method").delta_error_lof_minus_gof
    out["delta_error_all"] = {"per_method": {m: float(v[m]) for m in NAMES}, "mean": float(v.mean()),
                              "n_negative": int((v < 0).sum()), "n_zero": int((v == 0).sum()),
                              "n_positive": int((v > 0).sum())}
    pg = {}
    rows = []
    for g in MIXED:
        d = P[P.gene == g]
        per = {}
        for m in NAMES:
            c = d[CALL[m]].fillna("unknown").str.lower()
            ok = c != "unknown"
            go, lo_ = ok & (d.mechanism_label == "GoF"), ok & (d.mechanism_label == "LoF")
            gm, lm = int((c[go] != "pathogenic").sum()), int((c[lo_] != "pathogenic").sum())
            fp = stats.fisher_exact([[lm, int(lo_.sum()) - lm], [gm, int(go.sum()) - gm]])[1]
            per[m] = {"gof_missed": gm, "gof_n": int(go.sum()), "lof_missed": lm, "lof_n": int(lo_.sum()),
                      "delta": 100 * lm / lo_.sum() - 100 * gm / go.sum(), "fisher_p": float(fp)}
            rows.append({"gene": g, "method": m, **per[m]})
        dl = np.array([per[m]["delta"] for m in NAMES])
        pg[g] = {"per_method": per, "mean": float(dl.mean()), "n_positive": int((dl > 0).sum()),
                 "n_negative": int((dl < 0).sum()), "min_fisher_p": float(min(per[m]["fisher_p"] for m in NAMES)),
                 "n_gof": int((d.mechanism_label == "GoF").sum()), "n_lof": int((d.mechanism_label == "LoF").sum())}
        # variant-level interval on the mean contrast: resample GoF and LoF variants separately
        calls = np.array([[d[CALL[m]].fillna("unknown").str.lower().values] for m in NAMES])[:, 0, :]
        lab = d.mechanism_label.values
        gi, li = np.flatnonzero(lab == "GoF"), np.flatnonzero(lab == "LoF")

        def mean_delta(ix, calls=calls):
            vals = []
            for k in range(len(NAMES)):
                cg, cl_ = calls[k][ix[0]], calls[k][ix[1]]
                cg, cl_ = cg[cg != "unknown"], cl_[cl_ != "unknown"]
                if len(cg) == 0 or len(cl_) == 0:
                    return np.nan
                vals.append(100 * (cl_ != "pathogenic").mean() - 100 * (cg != "pathogenic").mean())
            return float(np.mean(vals))
        pg[g]["mean_lo"], pg[g]["mean_hi"] = boot_strat(rng, [gi, li], mean_delta, n=5000)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "panel_delta_error_by_gene.csv"), index=False)
    out["delta_error_by_gene"] = pg

    # ------------------------------------------------------------ LoGoFunc class calls
    lg = P[["gene", "mechanism_label"]].copy()
    lg["call"] = logo_calls(P)
    ct = pd.crosstab([lg.gene, lg.mechanism_label], lg.call).reindex(columns=["gof", "lof", "neutral"]).fillna(0).astype(int)
    ct.to_csv(os.path.join(RES, "panel_logofunc_calls.csv"))
    out["logofunc_calls"] = {f"{g}_{m}": {c: int(x) for c, x in r.items()} for (g, m), r in ct.iterrows()}
    mx = lg[lg.gene.isin(MIXED)]
    out["logofunc_calls"]["mixed_lof"] = {c: int((mx[mx.mechanism_label == "LoF"].call == c).sum()) for c in ["gof", "lof", "neutral"]}
    out["logofunc_calls"]["mixed_gof"] = {c: int((mx[mx.mechanism_label == "GoF"].call == c).sum()) for c in ["gof", "lof", "neutral"]}
    out["logofunc_calls"]["all_gof"] = {c: int((lg[lg.mechanism_label == "GoF"].call == c).sum()) for c in ["gof", "lof", "neutral"]}
    out["logofunc_calls"]["all_lof"] = {c: int((lg[lg.mechanism_label == "LoF"].call == c).sum()) for c in ["gof", "lof", "neutral"]}
    out["logofunc_calls"]["correct_overall_pct"] = float(100 * (lg.call == lg.mechanism_label.str.lower()).mean())
    pure = lg[~lg.gene.isin(MIXED)]
    out["logofunc_calls"]["correct_pure_pct"] = float(100 * (pure.call == pure.mechanism_label.str.lower()).mean())
    out["logofunc_calls"]["correct_mixed_pct"] = float(100 * (mx.call == mx.mechanism_label.str.lower()).mean())
    out["logofunc_calls"]["n_pure"] = int(len(pure))
    out["logofunc_calls"]["n_mixed"] = int(len(mx))
    # exact (Clopper-Pearson) upper bound on the share of mixed gene LoF variants called LoF
    n_ml = int((mx.mechanism_label == "LoF").sum())
    k_ml = int(((mx.mechanism_label == "LoF") & (mx.call == "lof")).sum())
    out["logofunc_calls"]["mixed_lof_n"] = n_ml
    out["logofunc_calls"]["mixed_lof_called_lof"] = k_ml
    out["logofunc_calls"]["mixed_lof_called_lof_upper_pct"] = float(
        100 * (stats.beta.ppf(0.975, k_ml + 1, n_ml - k_ml) if k_ml < n_ml else 1.0))
    # a rule that gives every variant the commoner mechanism of its gene
    maj = majority(P)
    out["logofunc_calls"]["gene_majority_correct"] = int((P.gene.map(maj) == P.mechanism_label).sum())
    out["logofunc_calls"]["logofunc_correct"] = int((lg.call == lg.mechanism_label.str.lower()).sum())
    out["logofunc_calls"]["gene_majority_correct_pct"] = float(100 * (P.gene.map(maj) == P.mechanism_label).mean())
    # share of the variance of the LoGoFunc GoF probability that lies between genes
    pg_ = pd.to_numeric(P["LoGoFunc_GOF"], errors="coerce")
    ok_ = pg_.notna()
    grand = pg_[ok_].mean()
    ss_b = sum(len(x) * (x.mean() - grand) ** 2 for _, x in pg_[ok_].groupby(P.gene[ok_]))
    out["logofunc_calls"]["gof_probability_variance_between_genes_pct"] = float(
        100 * ss_b / ((pg_[ok_] - grand) ** 2).sum())
    out["logofunc_calls"]["gof_probability_range"] = {
        g: [float(pg_[ok_ & (P.gene == g)].min()), float(pg_[ok_ & (P.gene == g)].max())] for g in GENES}
    out["logofunc_calls"]["specificity"] = {g: float(sp[(sp.gene == g) & (sp.method == "LoGoFunc")].specificity.iloc[0])
                                           for g in ["PIEZO1", "TRPV4"]}

    # ------------------------------------------------------------ stability
    dd, D = s8.ddg_tests(P, np.random.default_rng(s8.SEED))
    out["ddg"] = {k: (v_ if not isinstance(v_, (np.floating, np.integer)) else float(v_)) for k, v_ in dd.items()}
    out["ddg"]["gene_medians"] = {g: float(D[D.gene == g].ddg.median()) for g in GENES}
    wgd = {}
    for g in MIXED:
        s = D[D.gene == g]
        a, b = s[s.mechanism_label == "LoF"].ddg.values, s[s.mechanism_label == "GoF"].ddg.values
        lo, hi = boot_strat(rng, [np.arange(len(a)), np.arange(len(b))],
                            lambda ix: a[ix[0]].mean() - b[ix[1]].mean())
        wgd[g] = {"n_lof": int(len(a)), "n_gof": int(len(b)), "median_lof": float(np.median(a)),
                  "median_gof": float(np.median(b)), "median_diff": float(np.median(a) - np.median(b)),
                  "mean_diff": float(a.mean() - b.mean()), "mean_diff_lo": lo, "mean_diff_hi": hi}
        # Welch interval, which does not understate the uncertainty of a class of two or three
        if len(a) > 1 and len(b) > 1:
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            df_ = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            h = stats.t.ppf(0.975, df_) * np.sqrt(va + vb)
            wgd[g].update({"welch_lo": float(a.mean() - b.mean() - h), "welch_hi": float(a.mean() - b.mean() + h)})
    out["ddg_within_gene"] = wgd
    out["ddg"]["informative_n"] = int(D.gene.isin(MIXED).sum())
    out["ddg"]["informative_lof"] = int((D.gene.isin(MIXED) & (D.mechanism_label == "LoF")).sum())
    out["ddg"]["informative_gof"] = int((D.gene.isin(MIXED) & (D.mechanism_label == "GoF")).sum())
    out["ddg"]["pooled_median_diff"] = float(dd["median_lof"] - dd["median_gof"])

    # ------------------------------------------------------------ score-ddG coupling
    cp = s8.coupling(P)
    cp.to_csv(os.path.join(RES, "panel_coupling.csv"), index=False)
    out["coupling"] = {c: {r.method: {"rho": float(r.rho), "p": float(r.p), "lo": float(r.ci_lo), "hi": float(r.ci_hi),
                                      "q_within": float(r.q_within), "q_joint": float(r.q_joint), "n": int(r.n)}
                           for r in cp[cp.cohort == c].itertuples()} for c in ("GoF", "LoF")}
    logo = s8.leave_one_gene_out(P)
    logo.to_csv(os.path.join(RES, "panel_coupling_leave_one_gene_out.csv"), index=False)
    nt = logo[logo.left_out == "TRPV4"].set_index("method")
    out["coupling_without_trpv4"] = {m: {"rho": float(nt.loc[m, "rho"]), "p": float(nt.loc[m, "p"]),
                                         "n": int(nt.loc[m, "n"])} for m in NAMES}
    # TRPV4 alone, residue-clustered bootstrap, and partial correlation on burial
    G = P[(P.mechanism_label == "GoF") & P.ddg.notna()].copy()
    mp = pd.read_csv(os.path.join(ROOT, "panel", "s2_variant_mapping.csv"), dtype={"id": str})
    G = G.merge(mp[["id", "rsa_alone"]], on="id", how="left")
    rob = {}
    for m in NAMES:
        sc = SCORE[m]
        d = G.dropna(subset=[sc]).copy()
        d["x"] = s8.tf(d[sc].astype(float), dict((a, t) for a, _, _, t in s8.METHODS)[m])
        d["xc"] = d.x - d.groupby("gene").x.transform("mean")
        d["yc"] = d.ddg - d.groupby("gene").ddg.transform("mean")
        cl = list(d.groupby(["gene", "pos"]).indices.values())
        xv, yv = d.xc.values, d.yc.values
        bs = np.empty(4000)
        for b in range(4000):
            ix = np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))])
            bs[b] = stats.spearmanr(xv[ix], yv[ix])[0]
        tr = d[d.gene == "TRPV4"]
        r = d.dropna(subset=["rsa_alone"]).copy()
        r["rc"] = r.rsa_alone - r.groupby("gene").rsa_alone.transform("mean")
        rx, ry, rr = r.xc.rank().values, r.yc.rank().values, r.rc.rank().values
        ex = rx - np.polyval(np.polyfit(rr, rx, 1), rr)
        ey = ry - np.polyval(np.polyfit(rr, ry, 1), rr)
        pr, pp = stats.pearsonr(ex, ey)
        rob[m] = {"cluster_lo": float(np.nanpercentile(bs, 2.5)), "cluster_hi": float(np.nanpercentile(bs, 97.5)),
                  "n_residues": int(len(cl)), "rho_trpv4": float(stats.spearmanr(tr.x, tr.ddg)[0]),
                  "n_trpv4": int(len(tr)), "partial_rsa": float(pr), "partial_rsa_p": float(pp), "n_rsa": int(len(r))}
    out["coupling_robustness"] = rob

    # ------------------------------------------------------------ structural context of the panel
    st = s8.structural(set(P.id))["primary"]
    mp_ = mp[mp.mapped & mp.id.isin(set(P.id))]
    out["structural"] = {k: st[k] for k in ["n_in_cohort", "n_mapped", "n_interface", "pct_interface",
                                           "per_gene_interface_pct", "per_gene_mapped", "dc_n", "dc_hl", "dc_hl_ci",
                                           "dc_interface_hl", "dc_interface_ci"]}
    out["structural"]["per_gene_interface_n"] = {g: int(mp_[mp_.gene == g].is_interface.astype(bool).sum())
                                                 for g in GENES}
    v_ = {g: x for g, x in out["structural"]["per_gene_interface_pct"].items()}
    out["structural"]["min_gene"], out["structural"]["max_gene"] = min(v_, key=v_.get), max(v_, key=v_.get)
    out["structural"]["min_pct"], out["structural"]["max_pct"] = float(min(v_.values())), float(max(v_.values()))

    # ------------------------------------------------------------ supplementary tables
    P[["gene", "id", "protein_change", "key", "mechanism_label", "clnsig", "clnrev"]].to_csv(
        os.path.join(RES, "panel_clinvar_status_in_dbnsfp.csv"), index=False)
    keep = ["gene", "id", "protein_change", "key", "mechanism_label", "ddg"] + \
        EXPORT_SCORES + [CALL[m] for m in NAMES]
    ren = {"key": "grch38_variant", "ddg": "premps_ddg_kcal_per_mol", "esm1b_llr_score": "esm1b_negative_llr",
           "primateai3d_score": "primateai_score", "pred_primateai3d": "pred_primateai", "id": "clinvar_variation_id"}
    S1 = P[keep].rename(columns=ren)
    S1["logofunc_class_call"] = lg.call.values
    au = audit.set_index(["gene", "id"])
    for c in ["clinvar_title", "clinvar_classification", "clinvar_review_status", "clinvar_conditions",
              "disorders_with_mechanism", "source_pubmed"]:
        S1[c] = [au.loc[(g, i), c] for g, i in zip(P.gene, P.id)]
    S1["clinvar_retrieved"] = RETRIEVED
    S1 = S1.merge(mp[["id", "entry", "mapped", "is_interface"]].rename(
        columns={"id": "clinvar_variation_id", "entry": "structure_entry", "mapped": "mapped_on_structure",
                 "is_interface": "at_subunit_interface"}), on="clinvar_variation_id", how="left")
    mx_ = pd.read_csv(os.path.join(ROOT, "panel", "s4_ddg_matrix.csv"), dtype={"id": str})
    cols_ = [c for c in ["id", "ddg_C_cryoem_chain", "ddg_D_cryoem_assembly", "d_minus_c"] if c in mx_.columns]
    S1 = S1.merge(mx_[cols_].rename(columns={"id": "clinvar_variation_id"}), on="clinvar_variation_id", how="left")
    lead = ["gene", "clinvar_variation_id", "clinvar_title", "protein_change", "grch38_variant", "mechanism_label",
            "clinvar_classification", "clinvar_review_status", "clinvar_conditions",
            "disorders_with_mechanism", "source_pubmed", "clinvar_retrieved"]
    S1[lead + [c for c in S1.columns if c not in lead]].to_csv(
        os.path.join(SUP, "Table_S1_panel_variants.csv"), index=False)

    # Table S4: the disorder table, then every variant of the earlier panel with the reason it stays or goes
    dis = pd.DataFrame([{"gene": g, "clinvar_condition": t, "mechanism": v[0], "inheritance": v[1], "basis": v[2],
                         "source_pubmed": v[3]} for g, d_ in DISORDERS.items() for t, v in d_.items()])
    dis.to_csv(os.path.join(SUP, "Table_S4a_disorder_mechanisms.csv"), index=False)
    # the supplement gives the rule's outcome; the earlier labels stay in results/panel_label_audit.csv
    pub = audit.drop(columns=["label_before"]).merge(
        candidate_predictions, on=["gene", "id"], how="left", validate="1:1"
    ).rename(columns={"id": "clinvar_variation_id"})
    pub["reason"] = pub.reason.replace({"unchanged": "in the panel", "relabelled": "in the panel"})
    pub.to_csv(os.path.join(SUP, "Table_S4b_panel_variant_selection.csv"), index=False)
    pd.DataFrame([{"panel_rule": k, **v} for k, v in out["sensitivity"].items()]).to_csv(
        os.path.join(SUP, "Table_S4c_panel_sensitivity.csv"), index=False)

    # Table S5: the benign variants used for specificity
    kb = ["gene", "id", "protein_change", "key"] + EXPORT_SCORES + [CALL[m] for m in NAMES]
    Bn[[c for c in kb if c in Bn.columns]].rename(columns=ren).to_csv(
        os.path.join(SUP, "Table_S5_benign_variants.csv"), index=False)

    json.dump(out, open(os.path.join(RES, "panel_numbers.json"), "w"), indent=1, default=float)

    # ------------------------------------------------------------ console
    pd.set_option("display.width", 220)
    print("score corrections:")
    for r in log:
        print(f"  {r['set']:8s} {r['method']:14s} n={r['n']} score differs={r['score_differs']} call changes={r['call_changes']} {r['changed'][:8]}")
    print("\nFNR by gene (%):\n", piv.round(0).to_string())
    print("mean FNR:", {m: round(x, 1) for m, x in sorted(out["fnr_mean"].items(), key=lambda kv: kv[1])})
    print("\nper-gene specificity / AUROC:\n", sp.round(2).to_string(index=False))
    print("\nwithin-gene AUROC:\n", wg.round(3).to_string(index=False))
    print("\ndelta error all:", {k: (round(x, 1) if isinstance(x, float) else x) for k, x in out["delta_error_all"].items() if k != "per_method"})
    for g in MIXED:
        print(g, "mean", round(pg[g]["mean"], 1), [round(pg[g]["mean_lo"], 1), round(pg[g]["mean_hi"], 1)],
              "+", pg[g]["n_positive"], "-", pg[g]["n_negative"], "min Fisher p", round(pg[g]["min_fisher_p"], 3))
    print("\nLoGoFunc calls:\n", ct.to_string()); print({k: v for k, v in out["logofunc_calls"].items() if "pct" in k})
    print("\nddg:", {k: v for k, v in out["ddg"].items() if k not in ("gene_means",)})
    print("within-gene ddg:", wgd)
    print("\ncoupling GoF:", {m: round(x["rho"], 2) for m, x in out["coupling"]["GoF"].items()})
    print("without TRPV4:", {m: round(x["rho"], 2) for m, x in out["coupling_without_trpv4"].items()})
    print("robustness:", {m: {k: round(x, 2) for k, x in v_.items()} for m, v_ in rob.items()})
    print("cohort:", out["cohort"])


if __name__ == "__main__":
    main()
