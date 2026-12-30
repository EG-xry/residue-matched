"""
a2 - Primary KCNQ4 analyses and supporting comparisons. See also a5 for follow-up analyses.

Input : data/kcnq4_assay_table.csv, data/kcnq4_synonymous_controls.csv, results/a1_join_report.json (a1)
Output: results/kcnq4_numbers.json, results/kcnq4_auroc.csv, results/kcnq4_segments.csv,
        results/kcnq4_logofunc_calls.csv, results/kcnq4_clinvar_by_class.csv

DESIGN

  Classes are the assay authors' own groups (Zheng et al. 2022, Datasets C-F), measured with
  each variant expressed alone. No threshold is chosen here.
      current_reduced   loss of current                            915  } loss type  1,068
      gating_right      normal current, dV1/2 >= +10 mV            153  } (harder to open)
      current_enhanced  gain of current                             43  } gain type    119
      gating_left       normal current, dV1/2 <= -10 mV             76  } (easier to open)
      normal            normal current, |dV1/2| < 10 mV          2,898   reference

  Two questions, kept apart:
      WHETHER  does a score separate an altered class from the normal class?
      HOW      among altered variants, does a score separate gain type from loss type
               (and, as finer cuts, leftward from rightward gating shifts, enhanced from
               reduced current, and a current defect from a gating defect)?

  Pathogenicity scores are oriented so higher means more damaging. Mechanism scores
  retain their stated orientations. Stability is the signed ddG (positive = destabilising).

  The unit of resampling is the residue, not the variant: substitutions at one position
  share their structural context. Intervals are percentile intervals from a bootstrap that
  resamples the residues with replacement (N_BOOT draws, fixed seed). Paired differences
  between two scores, or two contrasts, reuse the same draws.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import sparse, stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
SEED = 20261208
N_BOOT = 5000

PREDICTORS = {
    "AlphaMissense": "alphamissense",
    "ESM-1b": "esm1b_neg_llr",
    "REVEL": "revel",
    "CADD": "cadd_phred",
    "MutPred2": "mutpred2",
    "PrimateAI": "primateai",
    "LoGoFunc": "logofunc_path",
}
ENGINES = ["FoldX", "Rosetta", "Foldetta"]
MEMBRANE = (97, 322)          # S1 to S6, UniProt P56696

LOSS = ["current_reduced", "gating_right"]
GAIN = ["current_enhanced", "gating_left"]
CONTRASTS = {
    # WHETHER: altered class against the normal class
    "loss_type_vs_normal": (LOSS, ["normal"]),
    "gain_type_vs_normal": (GAIN, ["normal"]),
    "current_reduced_vs_normal": (["current_reduced"], ["normal"]),
    "gating_right_vs_normal": (["gating_right"], ["normal"]),
    "current_enhanced_vs_normal": (["current_enhanced"], ["normal"]),
    "gating_left_vs_normal": (["gating_left"], ["normal"]),
    "gating_shift_vs_normal": (["gating_right", "gating_left"], ["normal"]),
    "any_altered_vs_normal": (LOSS + GAIN, ["normal"]),
    # HOW: one altered class against another
    "gain_vs_loss": (GAIN, LOSS),
    "left_vs_right": (["gating_left"], ["gating_right"]),
    "enhanced_vs_reduced": (["current_enhanced"], ["current_reduced"]),
    "current_vs_gating_defect": (["current_reduced"], ["gating_right", "gating_left"]),
}
WHETHER = [c for c in CONTRASTS if c.endswith("_vs_normal")]
HOW = [c for c in CONTRASTS if not c.endswith("_vs_normal")]


class Boot:
    """Residue-clustered bootstrap. W[b, i] = times variant i appears in draw b."""

    def __init__(self, df, n=N_BOOT, seed=SEED):
        self.df = df.reset_index(drop=True)
        codes, uniq = pd.factorize(self.df.position.values)
        self.n_res = len(uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, self.n_res, size=(n, self.n_res))
        counts = np.zeros((n, self.n_res), dtype=np.float32)
        rows = np.repeat(np.arange(n), self.n_res)
        np.add.at(counts, (rows, draws.ravel()), 1.0)
        self.W = counts[:, codes]                       # n_boot x n_variants
        self.cls = self.df.assay_class.values

    def mask(self, classes):
        return np.isin(self.cls, classes)

    def auc(self, col, pos, neg):
        """Point AUROC and its bootstrap vector for one score and one contrast."""
        x = self.df[col].values.astype(float)
        ok = ~np.isnan(x)
        ip = np.flatnonzero(self.mask(pos) & ok)
        ineg = np.flatnonzero(self.mask(neg) & ok)
        if len(ip) == 0 or len(ineg) == 0:
            return np.nan, np.full(self.W.shape[0], np.nan), len(ip), len(ineg)
        vals = np.concatenate([x[ip], x[ineg]])
        u, inv = np.unique(vals, return_inverse=True)
        inv_p, inv_n = inv[:len(ip)], inv[len(ip):]
        U = len(u)

        # one-hot maps from variants to the sorted unique score values
        Mp = sparse.csr_matrix((np.ones(len(ip)), (inv_p, np.arange(len(ip)))), shape=(U, len(ip)))
        Mn = sparse.csr_matrix((np.ones(len(ineg)), (inv_n, np.arange(len(ineg)))), shape=(U, len(ineg)))

        def weighted(wp, wn):
            # wp: (B, p) weights of positives, wn: (B, n) weights of negatives
            pu = np.asarray(Mp @ wp.T.astype(np.float64)).T      # (B, U) weight of positives at each value
            nu = np.asarray(Mn @ wn.T.astype(np.float64)).T
            below = np.cumsum(nu, axis=1) - nu
            num = (pu * (below + 0.5 * nu)).sum(axis=1)
            den = pu.sum(axis=1) * nu.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return num / den

        point = weighted(np.ones((1, len(ip))), np.ones((1, len(ineg))))[0]
        boot = np.empty(self.W.shape[0])
        step = 500
        for s in range(0, self.W.shape[0], step):
            boot[s:s + step] = weighted(self.W[s:s + step][:, ip], self.W[s:s + step][:, ineg])
        return float(point), boot, int(len(ip)), int(len(ineg))

    def index_samples(self):
        for w in self.W:
            yield np.repeat(np.arange(len(w)), w.astype(int))

    def stat(self, fn):
        """Bootstrap any statistic fn(index_array) -> float."""
        full = np.arange(len(self.df))
        point = fn(full)
        vals = np.array([fn(s) for s in self.index_samples()], float)
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        return float(point), float(lo), float(hi)


def ci(v):
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def auroc_block(boot, scores, label, contrasts=CONTRASTS):
    rows, vecs = [], {}
    for name, col in scores.items():
        for cname, (pos, neg) in contrasts.items():
            p, v, npos, nneg = boot.auc(col, pos, neg)
            lo, hi = ci(v)
            rows.append({"set": label, "score": name, "column": col, "contrast": cname,
                         "n_pos": npos, "n_neg": nneg, "auroc": p, "lo": lo, "hi": hi})
            vecs[(name, cname)] = (p, v)
    return pd.DataFrame(rows), vecs


def diff(a, b):
    """a, b are (point, vector) pairs from the same Boot."""
    d = a[1] - b[1]
    lo, hi = ci(d)
    return {"diff": float(a[0] - b[0]), "lo": lo, "hi": hi}


def main():
    t = pd.read_csv(os.path.join(DATA, "kcnq4_assay_table.csv"),
                    dtype={"clinvar_ids": str, "clinvar_other_ids": str})
    syn = pd.read_csv(os.path.join(DATA, "kcnq4_synonymous_controls.csv"))
    t["esm1b_neg_llr"] = -t["esm1b_llr"]
    t["logofunc_path"] = 1.0 - t["logofunc_neutral"]
    t["logofunc_direction"] = t["logofunc_gof"] - t["logofunc_lof"]
    t["abs_FoldX_sub"] = t["FoldX_sub"].abs()
    t["abs_dv"] = t["dv"].abs()
    t["normal_current"] = t.assay_class.isin(["normal", "gating_right", "gating_left"])
    t["gating_shift"] = t.assay_class.isin(["gating_right", "gating_left"])
    t["loss_type"] = t.assay_class.isin(LOSS)
    t["gain_type"] = t.assay_class.isin(GAIN)
    t["membrane"] = t.position.between(*MEMBRANE)
    t["expt_structure"] = t.structure_type.eq("PDB")

    out = {"seed": SEED, "n_boot": N_BOOT}

    # ---------------------------------------------------------------- cohort description
    cc = t.assay_class.value_counts()
    n = {"total": int(len(t)), "residues": int(t.position.nunique())}
    for k in ["current_reduced", "current_enhanced", "gating_right", "gating_left", "normal"]:
        n[k] = int(cc[k])
    n["loss_type"] = n["current_reduced"] + n["gating_right"]
    n["gain_type"] = n["current_enhanced"] + n["gating_left"]
    n["gating_shift"] = n["gating_right"] + n["gating_left"]
    n["altered"] = n["loss_type"] + n["gain_type"]
    n["normal_current"] = int(t.normal_current.sum())
    n["with_dv"] = int(t.dv.notna().sum())
    n["without_dv"] = int(t.dv.isna().sum())
    for k in ["loss_type", "gain_type", "altered", "normal", "current_reduced"]:
        n[k + "_pct"] = 100 * n[k] / n["total"]
    n["gating_shift_pct_of_normal_current"] = 100 * n["gating_shift"] / n["normal_current"]
    out["n"] = n
    out["class_ranges"] = {
        k: {"current_min": float(g.current.min()), "current_max": float(g.current.max()),
            "current_median": float(g.current.median()),
            "dv_min": float(g.dv.min()), "dv_max": float(g.dv.max())}
        for k, g in t.groupby("assay_class")}
    nb = out["class_ranges"]["normal"]
    out["synonymous"] = {
        "n": int(len(syn)), "current_mean": float(syn.current.mean()), "current_sd": float(syn.current.std()),
        "current_min": float(syn.current.min()), "current_max": float(syn.current.max()),
        "dv_mean": float(syn.dv.mean()), "dv_sd": float(syn.dv.std()),
        "n_abs_dv_ge_10": int((syn.dv.abs() >= 10).sum()),
        "n_current_outside_normal_range": int(((syn.current < nb["current_min"]) |
                                               (syn.current > nb["current_max"])).sum()),
    }
    out["coverage"] = {k: int(t[c].notna().sum()) for k, c in PREDICTORS.items()}
    out["coverage"].update({"FoldX": int(t.FoldX_sub.notna().sum()),
                            "Rosetta": int(t.Rosetta_sub.notna().sum()),
                            "Foldetta": int(t.Foldetta_sub.notna().sum()),
                            "expt_structure": int(t.expt_structure.sum()),
                            "alphafold_model": int((~t.expt_structure).sum()),
                            "cryoem_7byl": int(t.structure.eq("7byl_A").sum())})
    out["esm1b_positive_llr"] = int((t.esm1b_llr > 0).sum())
    out["protein_variants_from_two_snvs"] = int((t.n_snv > 1).sum())

    # ---------------------------------------------------------------- AUROC tables
    B = Boot(t)
    scores_all = {**PREDICTORS, "FoldX": "FoldX_sub", "|FoldX|": "abs_FoldX_sub",
                  "LoGoFunc P(GoF)": "logofunc_gof", "LoGoFunc P(LoF)": "logofunc_lof",
                  "LoGoFunc direction": "logofunc_direction"}
    A_all, V_all = auroc_block(B, scores_all, "all")

    tm = t[t.membrane]
    Bm = Boot(tm)
    A_tm, V_tm = auroc_block(Bm, {**PREDICTORS, "FoldX": "FoldX_sub", "LoGoFunc P(GoF)": "logofunc_gof",
                                  "LoGoFunc direction": "logofunc_direction"}, "membrane")
    out["n_membrane"] = {k: int(v) for k, v in tm.assay_class.value_counts().items()}
    out["n_membrane"].update({"total": int(len(tm)), "loss_type": int(tm.loss_type.sum()),
                              "gain_type": int(tm.gain_type.sum())})

    eng = {f"{e} ({w})": f"{e}_{s}" for e in ENGINES for w, s in (("subunit", "sub"), ("assembly", "comp"))}
    ex = t[t.expt_structure]
    Be = Boot(ex)
    A_ex, V_ex = auroc_block(Be, {**eng, "AlphaMissense": "alphamissense"}, "expt_structure")
    out["n_expt"] = {k: int(v) for k, v in ex.assay_class.value_counts().items()}
    out["n_expt"].update({"total": int(len(ex)), "loss_type": int(ex.loss_type.sum()),
                          "gain_type": int(ex.gain_type.sum())})

    cryo = t[t.structure.eq("7byl_A")]
    Bc = Boot(cryo)
    A_cr, V_cr = auroc_block(Bc, eng, "cryoem_7byl")
    out["n_cryo"] = {k: int(v) for k, v in cryo.assay_class.value_counts().items()}
    out["n_cryo"].update({"total": int(len(cryo)), "loss_type": int(cryo.loss_type.sum()),
                          "gain_type": int(cryo.gain_type.sum())})

    # a5 excludes the canonical SNV matches. Here remove every ClinVar protein
    # match, including non-SNV nucleotide changes with the same consequence.
    no_record = t[t.clinvar_ids.isna() & t.clinvar_other_ids.isna()]
    no_cv_contrasts = {key: CONTRASTS[key] for key in
                       ("current_reduced_vs_normal", "current_enhanced_vs_normal", "enhanced_vs_reduced")}
    A_no_cv, _ = auroc_block(Boot(no_record, n=2000), {**PREDICTORS, "FoldX": "FoldX_sub"},
                             "no_clinvar_any_allele", no_cv_contrasts)
    A = pd.concat([A_all, A_tm, A_ex, A_cr, A_no_cv], ignore_index=True)
    A.to_csv(os.path.join(RES, "kcnq4_auroc.csv"), index=False)
    out["auroc"] = {}
    for _, r in A.iterrows():
        out["auroc"].setdefault(r["set"], {}).setdefault(r["score"], {})[r["contrast"]] = {
            "auroc": r["auroc"], "lo": r["lo"], "hi": r["hi"],
            "n_pos": int(r["n_pos"]), "n_neg": int(r["n_neg"])}

    P = list(PREDICTORS)

    def span(tab, contrast):
        v = [tab[n_][contrast]["auroc"] for n_ in P]
        return {"min": float(min(v)), "max": float(max(v)),
                "argmin": P[int(np.argmin(v))], "argmax": P[int(np.argmax(v))]}
    out["predictor_range"] = {c: span(out["auroc"]["all"], c) for c in CONTRASTS}
    out["predictor_range_membrane"] = {c: span(out["auroc"]["membrane"], c) for c in CONTRASTS}

    out["no_clinvar_any_allele"] = {
        "n_removed": len(t) - len(no_record), "n": len(no_record), "n_boot": 2000,
        "by_class": no_record.assay_class.value_counts().to_dict(),
        "range": {c: span(out["auroc"]["no_clinvar_any_allele"], c) for c in no_cv_contrasts},
    }

    # ---------------------------------------------------------------- paired differences
    pr = {"loss_minus_gain_detection": {}, "alphamissense_minus_foldx": {}, "assembly_minus_subunit": {},
          "loss_minus_gain_detection_membrane": {}}
    for name in list(PREDICTORS) + ["FoldX"]:
        pr["loss_minus_gain_detection"][name] = diff(V_all[(name, "loss_type_vs_normal")],
                                                     V_all[(name, "gain_type_vs_normal")])
        pr["loss_minus_gain_detection_membrane"][name] = diff(V_tm[(name, "loss_type_vs_normal")],
                                                              V_tm[(name, "gain_type_vs_normal")])
    for c in CONTRASTS:
        pr["alphamissense_minus_foldx"][c] = diff(V_all[("AlphaMissense", c)], V_all[("FoldX", c)])
    for e in ENGINES:
        pr["assembly_minus_subunit"][e] = {
            c: diff(V_cr[(f"{e} (assembly)", c)], V_cr[(f"{e} (subunit)", c)])
            for c in ["loss_type_vs_normal", "gain_type_vs_normal", "current_reduced_vs_normal",
                      "any_altered_vs_normal"]}
    out["paired"] = pr

    # ---------------------------------------------------------------- continuous relations
    cur = t.current.values
    adv = t.abs_dv.values
    ncm = t.normal_current.values

    def spear(col, y, mask=None):
        x = t[col].values.astype(float)

        def f(idx):
            xi, yi = x[idx], y[idx]
            keep = ~np.isnan(xi) & ~np.isnan(yi)
            if mask is not None:
                keep &= mask[idx]
            if keep.sum() < 5:
                return np.nan
            return stats.spearmanr(xi[keep], yi[keep])[0]
        p, lo, hi = B.stat(f)
        return {"rho": p, "lo": lo, "hi": hi}
    sp = {"current_all": {}, "abs_dv_normal_current": {}, "foldx_all": {}}
    fx = t.FoldX_sub.values
    for name, col in {**PREDICTORS, "FoldX": "FoldX_sub"}.items():
        sp["current_all"][name] = spear(col, cur)
        sp["abs_dv_normal_current"][name] = spear(col, adv, ncm)
        if name != "FoldX":
            sp["foldx_all"][name] = spear(col, fx)
    out["spearman"] = sp

    # ---------------------------------------------------------------- LoGoFunc class calls
    lg = t.dropna(subset=["logofunc_gof"])
    order = ["current_reduced", "gating_right", "current_enhanced", "gating_left", "normal"]
    ct = pd.crosstab(lg.assay_class, lg.logofunc_call).reindex(
        index=order, columns=["gof", "lof", "neutral"]).fillna(0).astype(int)
    ct.to_csv(os.path.join(RES, "kcnq4_logofunc_calls.csv"))
    calls = {k: {c: int(v) for c, v in row.items()} for k, row in ct.iterrows()}
    for agg, parts in {"loss_type": LOSS, "gain_type": GAIN, "total": order}.items():
        calls[agg] = {c: int(ct.loc[parts, c].sum()) for c in ct.columns}
    for k in calls:
        tot = sum(calls[k].values())
        calls[k]["n"] = tot
        for c in ["gof", "lof", "neutral"]:
            calls[k][c + "_pct"] = 100 * calls[k][c] / tot if tot else float("nan")
    out["logofunc_calls"] = calls

    # ---------------------------------------------------------------- location
    seg_order = t.groupby("segment").position.min().sort_values().index
    seg = t.groupby("segment").agg(
        n=("variant", "size"),
        loss=("loss_type", "sum"), gain=("gain_type", "sum"),
        current_reduced=("assay_class", lambda s: int((s == "current_reduced").sum())),
        gating_right=("assay_class", lambda s: int((s == "gating_right").sum())),
        gating_left=("assay_class", lambda s: int((s == "gating_left").sum())),
        current_enhanced=("assay_class", lambda s: int((s == "current_enhanced").sum())),
        n_normal_current=("normal_current", "sum")).loc[seg_order]
    seg["pct_loss"] = 100 * seg.loss / seg.n
    seg["pct_gain"] = 100 * seg.gain / seg.n
    seg["pct_shift_of_normal_current"] = 100 * (seg.gating_right + seg.gating_left) / seg.n_normal_current
    seg.to_csv(os.path.join(RES, "kcnq4_segments.csv"))
    out["segments"] = {k: {c: float(v) for c, v in row.items()} for k, row in seg.iterrows()}

    segv = t.segment.values
    gsv = t.gating_shift.values

    def rr_fn(in_region):
        def f(idx):
            m = ncm[idx]
            a = gsv[idx][m & in_region[idx]]
            b = gsv[idx][m & ~in_region[idx]]
            if len(a) == 0 or len(b) == 0 or b.mean() == 0:
                return np.nan
            return a.mean() / b.mean()
        return f
    s4 = segv == "S4"
    p, lo, hi = B.stat(rr_fn(s4))
    d4, de = t[ncm & s4], t[ncm & ~s4]
    out["s4"] = {"rr": p, "lo": lo, "hi": hi, "n": int(len(d4)), "shifted": int(d4.gating_shift.sum()),
                 "pct": float(100 * d4.gating_shift.mean()), "n_else": int(len(de)),
                 "shifted_else": int(de.gating_shift.sum()), "pct_else": float(100 * de.gating_shift.mean())}
    out["membrane_share"] = {k: float(100 * t[t.assay_class == k].membrane.mean()) for k in order}
    out["membrane_share"]["loss_type"] = float(100 * t[t.loss_type].membrane.mean())
    out["membrane_share"]["gain_type"] = float(100 * t[t.gain_type].membrane.mean())
    out["membrane_share"]["all"] = float(100 * t.membrane.mean())

    # ---------------------------------------------------------------- stability by class
    grp = {"loss_type": t[t.loss_type], "gain_type": t[t.gain_type], "normal": t[t.assay_class == "normal"]}
    grp.update({k: g for k, g in t.groupby("assay_class")})
    out["foldx_by_class"] = {k: {"median": float(g.FoldX_sub.median()),
                                 "pct_ge_2": float(100 * (g.FoldX_sub >= 2).mean()),
                                 "pct_lt_1": float(100 * (g.FoldX_sub < 1).mean())} for k, g in grp.items()}
    out["alphamissense_by_class"] = {k: {"median": float(g.alphamissense.median()),
                                         "pct_likely_pathogenic": float(100 * (g.alphamissense >= 0.564).mean())}
                                     for k, g in grp.items()}
    # predictors where predicted destabilisation is absent
    lowd = t[t.FoldX_sub < 1.0]
    Bl = Boot(lowd)
    st = {"n": int(len(lowd)), "n_loss": int(lowd.loss_type.sum()), "n_gain": int(lowd.gain_type.sum()),
          "n_normal": int((lowd.assay_class == "normal").sum())}
    for c in ["loss_type_vs_normal", "gain_type_vs_normal", "any_altered_vs_normal"]:
        p, v, _, _ = Bl.auc("alphamissense", *CONTRASTS[c])
        lo, hi = ci(v)
        st[c] = {"auroc": p, "lo": lo, "hi": hi}
    out["alphamissense_where_ddg_below_1"] = st
    allp = {}
    for name, col in PREDICTORS.items():
        p_, v_, _, _ = Bl.auc(col, *CONTRASTS["any_altered_vs_normal"])
        lo_, hi_ = ci(v_)
        allp[name] = {"auroc": p_, "lo": lo_, "hi": hi_}
    vals_ = [allp[n_]["auroc"] for n_ in PREDICTORS]
    out["predictors_where_ddg_below_1"] = {
        "scores": allp, "min": float(min(vals_)), "max": float(max(vals_)),
        "argmin": list(PREDICTORS)[int(np.argmin(vals_))], "argmax": list(PREDICTORS)[int(np.argmax(vals_))],
        "min_lower_bound": float(min(allp[n_]["lo"] for n_ in PREDICTORS))}

    # ---------------------------------------------------------------- stricter gating threshold
    sens = {}
    for thr in (15, 20):
        keep = ~t.gating_shift | (t.abs_dv >= thr)
        d = t[keep]
        b = Boot(d)
        s = {"n_right": int((d.assay_class == "gating_right").sum()),
             "n_left": int((d.assay_class == "gating_left").sum())}
        for name, col in {"AlphaMissense": "alphamissense", "FoldX": "FoldX_sub"}.items():
            for c in ["gating_right_vs_normal", "gating_left_vs_normal", "left_vs_right", "gain_vs_loss"]:
                p, v, _, _ = b.auc(col, *CONTRASTS[c])
                lo, hi = ci(v)
                s.setdefault(name, {})[c] = {"auroc": p, "lo": lo, "hi": hi}
        sens[str(thr)] = s
    out["sensitivity_threshold"] = sens

    # ---------------------------------------------------------------- threshold sweep, every score
    SW = {**PREDICTORS, "FoldX": "FoldX_sub"}
    sweep = {}
    for thr in (10, 15, 20):
        d = t[~t.gating_shift | (t.abs_dv >= thr)]
        b = Boot(d, n=2000)
        s = {"n_right": int((d.assay_class == "gating_right").sum()),
             "n_left": int((d.assay_class == "gating_left").sum()), "scores": {}}
        for name, col in SW.items():
            s["scores"][name] = {}
            for c in ["gating_right_vs_normal", "gating_left_vs_normal", "left_vs_right"]:
                p, v, npos, nneg = b.auc(col, *CONTRASTS[c])
                lo, hi = ci(v)
                s["scores"][name][c] = {"auroc": p, "lo": lo, "hi": hi,
                                        "n_pos": npos, "n_neg": nneg}
        for c in ["gating_right_vs_normal", "gating_left_vs_normal", "left_vs_right"]:
            vals = [s["scores"][n_][c]["auroc"] for n_ in P]
            s.setdefault("predictor_range", {})[c] = {
                "min": float(min(vals)), "max": float(max(vals)),
                "argmin": P[int(np.argmin(vals))], "argmax": P[int(np.argmax(vals))]}
        sweep[str(thr)] = s
    out["sweep"] = sweep

    # ---------------------------------------------------------------- comparisons within a segment only
    # Position control: a pair of variants is compared only when both lie in the same segment
    # (15 segments), so that differences between regions of the protein cannot contribute.
    # Segments are combined with van Elteren weights, n_pos*n_neg/(n_pos+n_neg+1), so that the
    # long C-terminal region, which holds most pairs, does not dominate the estimate.
    seg_codes = pd.factorize(t.segment.values)[0]
    clsv = t.assay_class.values

    def strat_auc(x, pos, neg, idx):
        xi, ci_, si = x[idx], clsv[idx], seg_codes[idx]
        ok = ~np.isnan(xi)
        num = den = 0.0
        for sgm in np.unique(si):
            m = ok & (si == sgm)
            a = xi[m & np.isin(ci_, pos)]
            b_ = xi[m & np.isin(ci_, neg)]
            if len(a) == 0 or len(b_) == 0:
                continue
            r = stats.rankdata(np.concatenate([a, b_]))
            auc_s = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b_))
            w = len(a) * len(b_) / (len(a) + len(b_) + 1)        # van Elteren weight
            num += w * auc_s
            den += w
        return num / den if den else np.nan

    WS = {**PREDICTORS, "FoldX": "FoldX_sub", "LoGoFunc P(GoF)": "logofunc_gof",
          "LoGoFunc direction": "logofunc_direction"}
    WC = ["current_reduced_vs_normal", "gating_right_vs_normal", "current_enhanced_vs_normal",
          "gating_left_vs_normal", "loss_type_vs_normal", "gain_type_vs_normal",
          "enhanced_vs_reduced", "left_vs_right", "gain_vs_loss"]
    draws = [s_ for _, s_ in zip(range(1000), B.index_samples())]
    full = np.arange(len(t))
    within = {}
    for name, col in WS.items():
        x = t[col].values.astype(float)
        within[name] = {}
        for c in WC:
            pos, neg = CONTRASTS[c]
            point = strat_auc(x, pos, neg, full)
            bs = np.array([strat_auc(x, pos, neg, s_) for s_ in draws])
            lo, hi = ci(bs)
            # Count only scored substitutions at segments containing both classes.
            case = np.isfinite(x) & np.isin(clsv, pos)
            control = np.isfinite(x) & np.isin(clsv, neg)
            shared = np.intersect1d(seg_codes[case], seg_codes[control])
            eligible = np.isin(seg_codes, shared)
            within[name][c] = {"auroc": float(point), "lo": lo, "hi": hi,
                               "n_pos": int((case & eligible).sum()), "n_neg": int((control & eligible).sum())}
    out["auroc_within_segment"] = within
    out["n_boot_within_segment"] = len(draws)
    out["n_boot_sweep"] = 2000
    out["predictor_range_within_segment"] = {}
    for c in WC:
        vals = [within[n_][c]["auroc"] for n_ in P]
        out["predictor_range_within_segment"][c] = {
            "min": float(min(vals)), "max": float(max(vals)),
            "argmin": P[int(np.argmin(vals))], "argmax": P[int(np.argmax(vals))]}

    # ---------------------------------------------------------------- symmetry of detection on each axis
    sym = {"reduced_minus_enhanced": {}, "right_minus_left": {}}
    for name in list(PREDICTORS) + ["FoldX"]:
        sym["reduced_minus_enhanced"][name] = diff(V_all[(name, "current_reduced_vs_normal")],
                                                   V_all[(name, "current_enhanced_vs_normal")])
        sym["right_minus_left"][name] = diff(V_all[(name, "gating_right_vs_normal")],
                                             V_all[(name, "gating_left_vs_normal")])
    out["paired"]["symmetry"] = sym
    enh = t[t.assay_class == "current_enhanced"]
    out["n"]["enhanced_current_shift_10"] = int((enh.dv.abs() >= 10).sum())
    out["n"]["reduced_current_below_tenth"] = int((t[t.assay_class == "current_reduced"].current < 0.1).sum())
    out["n"]["reduced_current_with_dv"] = int(((t.assay_class == "current_reduced") & t.dv.notna()).sum())
    out["n"]["reduced_current_left_10"] = int(((t.assay_class == "current_reduced") & (t.dv <= -10)).sum())
    out["n"]["reduced_current_right_10"] = int(((t.assay_class == "current_reduced") & (t.dv >= 10)).sum())

    # ---------------------------------------------------------------- clinical variants against the assay
    with open(os.path.join(RES, "a1_join_report.json")) as stream:
        search = json.load(stream)["clinvar"]
    cl = t[t.clinvar_plp]
    if (search["snv_substitutions"] != t.clinvar_ids.notna().sum()
            or search["snv_any_plp"] != len(cl)
            or search["any_allele_substitutions"] != len(t) - len(no_record)
            or not t.clinvar_ids.notna().equals(t.clinvar.notna())):
        raise ValueError("Rebuild the assay table and join audit from the same ClinVar snapshot")
    out["clinvar_search"] = search
    matched = t[t.clinvar_ids.notna()]
    out["clinvar_snv_by_class"] = matched.assay_class.value_counts().to_dict()
    red = cl[cl.assay_class.eq("current_reduced")]
    if red.co_current.isna().any():
        raise ValueError("Missing coexpression value among P/LP reductions")
    discordant = red[red.co_current > 0.77]
    out["clinvar_reduced_above_threshold"] = discordant.set_index("variant")[
        ["current", "co_current", "clinvar", "clinvar_ids"]].to_dict("index")
    out["clinvar_gain_type"] = matched[matched.gain_type].set_index("variant")[
        ["current", "dv", "clinvar", "clinvar_ids", "assay_class"]].to_dict("index")
    out["clinvar_plp"] = {"n": int(len(cl)), **{k: int(v) for k, v in cl.assay_class.value_counts().items()},
                          "loss_type": int(cl.loss_type.sum()), "gain_type": int(cl.gain_type.sum())}
    pn = t[t.in_panel]
    out["panel"] = {"n": int(len(pn)), **{k: int(v) for k, v in pn.assay_class.value_counts().items()},
                    "loss_type": int(pn.loss_type.sum()), "gain_type": int(pn.gain_type.sum())}
    keepc = ["variant", "current", "current_sem", "n_cells", "dv", "assay_class", "alphamissense", "clinvar"]
    out["panel_not_loss_type"] = pn[~pn.loss_type][keepc].round(3).to_dict("records")
    out["clinvar_not_loss_type"] = cl[~cl.loss_type][keepc].round(3).to_dict("records")
    matched[["variant", "clinvar_ids", "clinvar", "clinvar_plp", "in_panel", "assay_class", "current",
             "co_current", "dv", "alphamissense", "FoldX_sub"]].to_csv(
        os.path.join(RES, "kcnq4_clinvar_by_class.csv"), index=False)

    json.dump(out, open(os.path.join(RES, "kcnq4_numbers.json"), "w"), indent=1)

    # ---------------------------------------------------------------- console summary
    pd.set_option("display.width", 250)

    def show(label, cols):
        q = A[A["set"] == label]
        print(f"\n=== {label} ===")
        print(q.pivot(index="score", columns="contrast", values="auroc").round(2)[cols].to_string())
    show("all", WHETHER); show("all", HOW); show("membrane", WHETHER); show("membrane", HOW)
    show("cryoem_7byl", ["loss_type_vs_normal", "gain_type_vs_normal", "gain_vs_loss"])
    f = lambda d: {k: [round(v["diff"], 3), round(v["lo"], 3), round(v["hi"], 3)] for k, v in d.items()}
    print("\nloss-minus-gain detection:", f(pr["loss_minus_gain_detection"]))
    print("  membrane only:", f(pr["loss_minus_gain_detection_membrane"]))
    print("AM minus FoldX:", f(pr["alphamissense_minus_foldx"]))
    for e in ENGINES:
        print("assembly minus subunit", e, f(pr["assembly_minus_subunit"][e]))
    print("\nn:", n)
    print("synonymous:", out["synonymous"])
    print("LoGoFunc calls:", {k: {c: v[c] for c in ("gof", "lof", "neutral")} for k, v in calls.items()})
    print("S4:", out["s4"])
    print("membrane share:", {k: round(v, 1) for k, v in out["membrane_share"].items()})
    print("FoldX by class:", {k: {a: round(b, 2) for a, b in v.items()} for k, v in out["foldx_by_class"].items()})
    print("AM by class:", {k: {a: round(b, 2) for a, b in v.items()} for k, v in out["alphamissense_by_class"].items()})
    print("AM where ddG<1:", st)
    print("Spearman current:", {k: round(v["rho"], 3) for k, v in sp["current_all"].items()})
    print("Spearman |dV| normal-current:", {k: round(v["rho"], 3) for k, v in sp["abs_dv_normal_current"].items()})
    print("sensitivity:", json.dumps(sens)[:1500])
    print("ClinVar P/LP:", out["clinvar_plp"], out["clinvar_not_loss_type"])
    print("panel:", out["panel"], out["panel_not_loss_type"])


if __name__ == "__main__":
    main()
