"""
panel_methods - Cohort definitions, rules and tests of the six gene clinical panel.

One cohort definition and one set of rules serve every analysis of the panel.
a3_panel.py imports these functions and applies the corrections listed in its header.

COHORT DEFINITIONS
  primary   ClinVar Pathogenic/Likely pathogenic, missense consequence, with a
            curated GoF/LoF mechanism label, in the six genes.
            = mechanism panel (130) minus
                PKD2 p.Ter969Trp  (ClinVar 4688161; stop-loss, not missense)
                PIEZO1 p.Val2171Phe (ClinVar 223131; ClinVar classification
                                     'Uncertain significance', included in the
                                     panel from the literature, PMID 26307916)
            -> 128 variants (82 GoF / 46 LoF). Used for every analysis of the panel.
  extension 19 ClinVar P/LP missense variants in the four mechanism-pure genes
            whose ClinVar condition text did not map to a mechanism keyword and
            were assigned the gene-level mechanism (9 GoF / 10 LoF). Used ONLY
            as a labelled robustness check (extended cohort 147 = 91 GoF / 56 LoF).
  benign    ClinVar Benign/Likely benign missense variants in the same genes,
            used only for specificity and balanced accuracy.

RULES
  Predictor calls come from the pipeline's per-gene benchmark tables
  (external/panel/per_gene/*_benchmark_joined_all_methods.csv); the
  thresholds behind them are restated in METHOD_THRESHOLDS and re-derived from
  the raw scores here as a check.
  False-negative rate (FNR) = share of P/LP variants NOT called pathogenic,
  among variants that have a prediction. An 'ambiguous' call is never credited
  as correct (it counts as a miss for sensitivity and as a non-benign call for
  specificity). Variants with no prediction are excluded from the denominator
  and coverage is reported separately.
  Delta-error = FNR(LoF) - FNR(GoF): positive = LoF variants missed more often.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.abspath(os.path.join(HERE, "..")), "external")
RES = os.path.join(ROOT, "panel")
SEED = 20261102
N_BOOT = 10000
N_PERM = 10000

GENES = ["TRPV4", "TRPC6", "PIEZO2", "PIEZO1", "KCNQ4", "PKD2"]
CATEGORY = {"TRPV4": "GoF-only", "TRPC6": "GoF-only", "PIEZO2": "Mixed",
            "PIEZO1": "Mixed", "KCNQ4": "LoF-only", "PKD2": "LoF-only"}
EXCLUDE = {"4688161": "stop-loss (p.Ter969Trp), not missense",
           "223131": "ClinVar 'Uncertain significance' (p.Val2171Phe)"}

# display name, call column, score column, transform (higher = more damaging)
METHODS = [
    ("CADD", "pred_cadd", "cadd_score", "id"),
    ("ESM-1b", "pred_esm1b", "esm1b_llr_score", "abs"),
    ("AlphaMissense", "pred_alphamissense", "alphamissense_score", "id"),
    ("EVE", "pred_eve", "eve_score_asm", "id"),
    ("REVEL", "pred_revel", "revel_score", "id"),
    ("PrimateAI-3D", "pred_primateai3d", "primateai3d_score", "id"),
    ("MutPred2", "pred_mutpred2", "mutpred2_score", "id"),
    ("V2P", "pred_v2p", "v2p_pathogenic", "id"),
    ("LoGoFunc", "pred_logofunc_path", "LoGoFunc_GOF", "id"),
]
METHOD_THRESHOLDS = {
    "CADD": "PHRED > 15 pathogenic; = 15 ambiguous; < 15 benign",
    "ESM-1b": "|LLR| > 8 pathogenic; 7-8 ambiguous; < 7 benign",
    "AlphaMissense": ">= 0.564 pathogenic; 0.34-0.564 ambiguous; < 0.34 benign",
    "EVE": "EVE class at 75% retention; if absent, > 0.65 pathogenic, < 0.35 benign",
    "REVEL": ">= 0.644 pathogenic; 0.290-0.644 ambiguous; <= 0.290 benign",
    "PrimateAI-3D": "> 0.80 pathogenic; 0.50-0.80 ambiguous; < 0.50 benign",
    "MutPred2": "> 0.68 pathogenic; 0.50-0.68 ambiguous; < 0.50 benign",
    "V2P": ">= 0.3985 pathogenic; otherwise benign",
    "LoGoFunc": ("predicted GoF/LoF with class probability >= gene cut-off "
                 "(Stein et al. Table S7; default 0.70) and >= 0.05 above "
                 "neutral -> pathogenic; neutral >= 0.55 -> benign; else ambiguous"),
}


def bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    q = pv[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    qq = np.empty(n)
    qq[order] = np.clip(q, 0, 1)
    out[ok] = qq
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def exact_auc_p(gof, lof):
    """Two-sided exact p by enumerating every label assignment at the observed
    class sizes; |AUC - 0.5| as the statistic."""
    s = np.concatenate([gof, lof])
    n, k = len(s), len(gof)
    obs = abs(auc(gof, lof) - 0.5)
    tot = ext = 0
    for idx in itertools.combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(idx)] = True
        tot += 1
        if abs(auc(s[m], s[~m]) - 0.5) >= obs - 1e-12:
            ext += 1
    return ext / tot, tot


def rank_biserial(a, b):
    return 2 * auc(a, b) - 1


def hodges_lehmann(x):
    x = np.asarray(x, float)
    i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2))


def boot_ci(x, stat, rng, n=N_BOOT):
    x = np.asarray(x, float)
    v = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def fisher_ci(r, n):
    if n <= 3 or np.isnan(r):
        return np.nan, np.nan
    z, se = np.arctanh(np.clip(r, -0.999999, 0.999999)), 1 / math.sqrt(n - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def tf(v, t):
    return np.abs(v) if t == "abs" else v


# ============================================================ cohort assembly
def load():
    core = pd.read_csv(os.path.join(ROOT, "panel/task6_mechanism_panel.csv"),
                       dtype={"id": str})
    extp = pd.read_csv(os.path.join(ROOT, "panel/"
                                    "expanded_mechanism_panel.csv"), dtype={"id": str})
    bj = pd.concat(
        [pd.read_csv(os.path.join(ROOT, "panel/per_gene/"
                                  f"{g}_benchmark_joined_all_methods.csv"),
                     dtype={"id": str}).assign(gene=g) for g in GENES],
        ignore_index=True)
    bj = bj.rename(columns={"variant": "protein_change"})
    return core, extp, bj


def build(core, extp, bj):
    keep = ["gene", "id", "protein_change", "true_phenotype", "true_mechanism"] + \
        [c for _, c, _, _ in METHODS] + [s for _, _, s, _ in METHODS] + \
        ["LoGoFunc_neutral", "LoGoFunc_LOF", "eve_class_75pct"]
    keep = list(dict.fromkeys(k for k in keep if k in bj.columns))
    ext_rows = extp[~extp.id.isin(set(core.id))].copy()
    ext_rows["cohort_source"] = "extension"
    core = core.copy()
    core["cohort_source"] = "core_panel"
    allv = pd.concat([core, ext_rows], ignore_index=True)
    allv = allv[["gene", "id", "variant", "amino_acid_change", "mechanism_label",
                 "premps_ddg_kcal_per_mol", "cohort_source"]].rename(
        columns={"variant": "genomic", "premps_ddg_kcal_per_mol": "ddg"})
    allv = allv.merge(bj[keep], on=["gene", "id"], how="left", validate="1:1")
    allv["excluded_reason"] = allv.id.map(EXCLUDE).fillna("")
    allv["primary"] = (allv.cohort_source == "core_panel") & (allv.excluded_reason == "")
    allv["extended"] = allv.primary | (allv.cohort_source == "extension")
    benign = bj[bj.true_phenotype == "benign"].copy()
    return allv, benign


# ======================================================== pathogenicity calls
def fnr_table(df, group_cols):
    rows = []
    for keys, g in df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for name, col, _, _ in METHODS:
            calls = g[col].fillna("unknown").str.lower()
            have = calls != "unknown"
            n = int(have.sum())
            miss = int((calls[have] != "pathogenic").sum())
            amb = int((calls[have] == "ambiguous").sum())
            rows.append(dict(zip(group_cols, keys), method=name, n_total=len(g),
                             n_with_prediction=n, coverage=n / len(g) if len(g) else np.nan,
                             n_missed=miss, n_ambiguous=amb,
                             fnr=100 * miss / n if n else np.nan))
    return pd.DataFrame(rows)


def specificity(benign, primary):
    rows = []
    for g in ("PIEZO1", "TRPV4", "POOLED"):
        b = benign if g == "POOLED" else benign[benign.gene == g]
        b = b[b.gene.isin(["PIEZO1", "TRPV4"])]
        p = primary[primary.gene.isin(["PIEZO1", "TRPV4"] if g == "POOLED" else [g])]
        for name, col, _, _ in METHODS:
            cb = b[col].fillna("unknown").str.lower()
            hb = cb != "unknown"
            spec = 100 * (cb[hb] == "benign").sum() / hb.sum() if hb.sum() else np.nan
            cp = p[col].fillna("unknown").str.lower()
            hp = cp != "unknown"
            sens = 100 * (cp[hp] == "pathogenic").sum() / hp.sum() if hp.sum() else np.nan
            rows.append(dict(scope=g, method=name, n_benign=int(hb.sum()),
                             n_pathogenic=int(hp.sum()), sensitivity=sens,
                             specificity=spec, balanced_accuracy=(sens + spec) / 2))
    return pd.DataFrame(rows)


def recheck_calls(df):
    """Re-derive each call from its raw score with the stated thresholds."""
    def c_cadd(s): return np.where(s > 15, "pathogenic", np.where(s == 15, "ambiguous", "benign"))
    def c_esm(s):
        a = np.abs(s); return np.where(a > 8, "pathogenic", np.where(a >= 7, "ambiguous", "benign"))
    def c_am(s): return np.where(s >= 0.564, "pathogenic", np.where(s < 0.34, "benign", "ambiguous"))
    def c_rev(s): return np.where(s >= 0.644, "pathogenic", np.where(s <= 0.290, "benign", "ambiguous"))
    def c_pai(s): return np.where(s > 0.80, "pathogenic", np.where(s < 0.50, "benign", "ambiguous"))
    def c_mp2(s): return np.where(s > 0.68, "pathogenic", np.where(s < 0.50, "benign", "ambiguous"))
    def c_v2p(s): return np.where(s >= 0.3985216152439556, "pathogenic", "benign")
    rules = {"CADD": c_cadd, "ESM-1b": c_esm, "AlphaMissense": c_am, "REVEL": c_rev,
             "PrimateAI-3D": c_pai, "MutPred2": c_mp2, "V2P": c_v2p}
    out = []
    for name, col, sc, _ in METHODS:
        if name not in rules:
            continue
        sub = df.dropna(subset=[sc])
        sub = sub[sub[col].fillna("unknown").str.lower() != "unknown"]
        re = rules[name](sub[sc].astype(float).values)
        out.append(dict(method=name, n=len(sub),
                        agree=float(np.mean(re == sub[col].str.lower().values))))
    return pd.DataFrame(out)


# ============================================================ mechanism tests
def within_gene(df):
    rows = []
    for gene in ("PIEZO1", "PIEZO2"):
        g = df[df.gene == gene]
        for name, _, sc, t in METHODS:
            s = g.dropna(subset=[sc])
            gof = tf(s[s.mechanism_label == "GoF"][sc].astype(float).values, t)
            lof = tf(s[s.mechanism_label == "LoF"][sc].astype(float).values, t)
            a = auc(gof, lof)
            p, tot = exact_auc_p(gof, lof)
            rows.append(dict(gene=gene, method=name, n_gof=len(gof), n_lof=len(lof),
                             auroc=a, p_exact=p, n_assignments=tot,
                             min_achievable_p=2 / tot))
    out = pd.DataFrame(rows)
    out["q_bh"] = bh(out.p_exact)
    return out


def delta_error(df):
    by = fnr_table(df, ["mechanism_label"]).pivot(index="method", columns="mechanism_label",
                                                   values="fnr")
    by["delta_error_lof_minus_gof"] = by["LoF"] - by["GoF"]
    nn = fnr_table(df, ["mechanism_label"]).pivot(index="method", columns="mechanism_label",
                                                   values="n_with_prediction")
    by["n_gof"], by["n_lof"] = nn["GoF"], nn["LoF"]
    return by.reset_index()


# ====================================================================== ddG
def ddg_tests(df, rng):
    d = df.dropna(subset=["ddg"]).copy()
    d["ddg_c"] = d.ddg - d.groupby("gene").ddg.transform("mean")
    gof, lof = d[d.mechanism_label == "GoF"], d[d.mechanism_label == "LoF"]
    out = {"n_gof": len(gof), "n_lof": len(lof),
           "median_gof": float(gof.ddg.median()), "median_lof": float(lof.ddg.median())}
    out["mwu_p"] = float(stats.mannwhitneyu(lof.ddg, gof.ddg, alternative="two-sided").pvalue)
    out["rank_biserial_lof_vs_gof"] = rank_biserial(lof.ddg.values, gof.ddg.values)
    bs = []
    a, b = lof.ddg.values, gof.ddg.values
    for _ in range(N_BOOT):
        bs.append(rank_biserial(a[rng.integers(0, len(a), len(a))],
                                b[rng.integers(0, len(b), len(b))]))
    out["rb_ci"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    # gene-centred, labels permuted within gene
    obs = rank_biserial(d[d.mechanism_label == "LoF"].ddg_c.values,
                        d[d.mechanism_label == "GoF"].ddg_c.values)
    out["rank_biserial_centered"] = obs
    lab = d.mechanism_label.values.copy()
    genes = d.gene.values
    cnt = 0
    for _ in range(N_PERM):
        perm = lab.copy()
        for gname in np.unique(genes):
            ix = np.flatnonzero(genes == gname)
            perm[ix] = rng.permutation(perm[ix])
        r = rank_biserial(d.ddg_c.values[perm == "LoF"], d.ddg_c.values[perm == "GoF"])
        cnt += abs(r) >= abs(obs) - 1e-12
    out["centered_perm_p"] = (cnt + 1) / (N_PERM + 1)
    for gname in ("PIEZO1", "PIEZO2"):
        s = d[d.gene == gname]
        p, tot = exact_auc_p(s[s.mechanism_label == "LoF"].ddg.values,
                             s[s.mechanism_label == "GoF"].ddg.values)
        out[f"{gname}_exact_p"] = p
        out[f"{gname}_n"] = [int((s.mechanism_label == "GoF").sum()),
                             int((s.mechanism_label == "LoF").sum())]
    out["gene_means"] = d.groupby("gene").ddg.mean().round(3).to_dict()
    return out, d


def coupling(df, centered=True):
    rows = []
    for coh in ("GoF", "LoF"):
        for name, _, sc, t in METHODS:
            s = df[df.mechanism_label == coh].dropna(subset=[sc, "ddg"]).copy()
            s["x"] = tf(s[sc].astype(float), t)
            if centered:
                s["x"] = s.x - s.groupby("gene").x.transform("mean")
                s["y"] = s.ddg - s.groupby("gene").ddg.transform("mean")
            else:
                s["y"] = s.ddg
            r, p = stats.spearmanr(s.x, s.y)
            lo, hi = fisher_ci(r, len(s))
            rows.append(dict(cohort=coh, method=name, n=len(s), rho=float(r),
                             p=float(p), ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out["q_within"] = np.concatenate([bh(out[out.cohort == c].p.values) for c in ("GoF", "LoF")])
    out["q_joint"] = bh(out.p.values)
    return out


def leave_one_gene_out(df):
    rows = []
    gof = df[df.mechanism_label == "GoF"]
    for drop in ["none"] + sorted(gof.gene.unique()):
        sub = gof if drop == "none" else gof[gof.gene != drop]
        c = coupling(sub.assign(mechanism_label="GoF"))
        c = c[c.cohort == "GoF"]
        for r in c.itertuples():
            rows.append(dict(left_out=drop, method=r.method, n=r.n, rho=r.rho, p=r.p))
    return pd.DataFrame(rows)


# ============================================================== structural
def structural(primary_ids):
    m = pd.read_csv(os.path.join(RES, "s2_variant_mapping.csv"), dtype={"id": str})
    mx = pd.read_csv(os.path.join(RES, "s4_ddg_matrix.csv"), dtype={"id": str})
    out = {}
    for label, ids in (("primary", primary_ids), ("prespecified_all_mapped", None)):
        mm = m[m.mapped] if ids is None else m[m.mapped & m.id.isin(ids)]
        tot = len(m) if ids is None else len(ids)
        x = mx if ids is None else mx[mx.id.isin(ids)]
        iface = mm.is_interface.astype(bool)
        bur = mm.buries_on_assembly.astype(bool)
        r = {"n_in_cohort": int(tot), "n_mapped": int(len(mm)),
             "n_interface": int(iface.sum()), "pct_interface": 100 * float(iface.mean()),
             "n_buried_flip": int(bur.sum()), "pct_buried_flip": 100 * float(bur.mean()),
             "n_far": int(mm.far_from_contact.astype(bool).sum()),
             "per_gene_interface_pct": (mm.groupby("gene").is_interface
                                        .apply(lambda s: 100 * s.astype(bool).mean())
                                        .round(1).to_dict()),
             "per_gene_mapped": mm.groupby("gene").size().to_dict()}
        for mech in ("GoF", "LoF"):
            s = mm[mm.mechanism_label == mech]
            r[f"{mech}_interface"] = [int(s.is_interface.astype(bool).sum()), int(len(s))]
        for gname in ("PIEZO1", "PIEZO2"):
            s = mm[mm.gene == gname]
            tab = [[int(s[(s.mechanism_label == k)].is_interface.astype(bool).sum()),
                    int((~s[(s.mechanism_label == k)].is_interface.astype(bool)).sum())]
                   for k in ("GoF", "LoF")]
            r[f"{gname}_fisher_p"] = float(stats.fisher_exact(tab)[1])
        dc = x.dropna(subset=["d_minus_c"])
        rng = np.random.default_rng(SEED)
        r["dc_n"] = int(len(dc))
        r["dc_hl"] = hodges_lehmann(dc.d_minus_c)
        r["dc_hl_ci"] = list(boot_ci(dc.d_minus_c.values, hodges_lehmann, rng))
        r["dc_wilcoxon_p"] = float(stats.wilcoxon(dc.d_minus_c).pvalue)
        fi = dc[dc.is_interface.astype(str) == "True"].d_minus_c
        nf = dc[dc.is_interface.astype(str) == "False"].d_minus_c
        far = dc[dc.far_from_contact.astype(str) == "True"].d_minus_c
        r["dc_interface_hl"] = hodges_lehmann(fi)
        r["dc_interface_ci"] = list(boot_ci(fi.values, hodges_lehmann, rng))
        r["dc_noninterface_hl"] = hodges_lehmann(nf)
        r["dc_noninterface_ci"] = list(boot_ci(nf.values, hodges_lehmann, rng))
        r["dc_far_hl"] = hodges_lehmann(far)
        r["dc_far_ci"] = list(boot_ci(far.values, hodges_lehmann, rng))
        r["iface_vs_far_mwu_p"] = float(stats.mannwhitneyu(fi, far).pvalue)
        r["dc_vs_dsasa_rho"], r["dc_vs_dsasa_p"] = [float(v) for v in
                                                    stats.spearmanr(dc.d_minus_c, dc.dsasa_interface)]
        r["per_gene_dc_rho"] = {g: round(float(stats.spearmanr(s.d_minus_c, s.dsasa_interface)[0]), 2)
                                for g, s in dc.groupby("gene")}
        import statsmodels.formula.api as smf
        mm2 = dc.assign(dsasa100=dc.dsasa_interface / 100)
        fit = smf.mixedlm("d_minus_c ~ dsasa100", mm2, groups=mm2.gene).fit(reml=True)
        r["mixed_beta_per_100A2"] = float(fit.params["dsasa100"])
        r["mixed_ci"] = [float(v) for v in fit.conf_int().loc["dsasa100"]]
        loc = dc.dropna(subset=["premps_location_C", "premps_location_D"])
        flip = (loc.premps_location_C == "SUR") & (loc.premps_location_D == "COR")
        isf = loc.is_interface.astype(str) == "True"
        r["flip_interface"] = [int(flip[isf].sum()), int(isf.sum())]
        r["flip_noninterface"] = [int(flip[~isf].sum()), int((~isf).sum())]
        r["reverse_flips"] = int(((loc.premps_location_C == "COR") &
                                  (loc.premps_location_D == "SUR")).sum())
        ca = x.dropna(subset=["c_minus_a"])
        r["ca_n"] = int(len(ca))
        r["ca_hl"] = hodges_lehmann(ca.c_minus_a)
        r["ca_ci"] = list(boot_ci(ca.c_minus_a.values, hodges_lehmann, rng))
        r["ca_wilcoxon_p"] = float(stats.wilcoxon(ca.c_minus_a).pvalue)
        out[label] = r
    return out


# =================================================================== main
