"""
a5 - Further KCNQ4 analyses: residue, size of the change, co-expression, noise.

Input : data/kcnq4_assay_table.csv (built by a1), data/kcnq4_synonymous_controls.csv
Output: results/kcnq4_followup.json, results/kcnq4_followup_auroc.csv

Everything here reuses the residue bootstrap of a2 (the 695 residues are resampled with
replacement, percentile intervals). Classes are still the assay authors' groups; the only
cuts added are ones the source study itself states:

  size          reduced current is split at 0.25 of wild type, below which the source
                fitted no activation curve: near total loss (766) and partial loss (149)
  co-expression impaired with wild type present when the co-expressed current is at or
                below 0.77 (the source's threshold); enhanced current persists when the
                co-expressed current is at or above 2.08 (the source's cutoff)
  residue       a variant is compared only with substitutions at its own residue; residues
                are combined with van Elteren weights. Because whole residues are
                resampled, each draw only changes how often a residue's stratum counts.
  reliable      a shift in dV1/2 is reliable when it exceeds 10 mV by two standard errors
                of its own measurement
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_kcnq4_tests as a2  # noqa: E402

DATA, RES = a2.DATA, a2.RES
SEED = a2.SEED
N_BOOT = 2000
P = list(a2.PREDICTORS)
SC = {**a2.PREDICTORS, "FoldX": "FoldX_sub"}
SC_DIR = {**SC, "LoGoFunc P(GoF)": "logofunc_gof", "LoGoFunc direction": "logofunc_direction"}
ENG = {"FoldX": "FoldX_sub", "Rosetta": "Rosetta_sub", "Foldetta": "Foldetta_sub"}

# calibrated evidence thresholds: AlphaMissense from Bergquist et al. 2025 (Table 2),
# REVEL from Pejaver et al. 2022 (Table 2); 0.564 is the AlphaMissense developers' class
THRESHOLDS = {
    "AlphaMissense": {"col": "alphamissense",
                      "cuts": {"developer": 0.564, "supporting": 0.792, "moderate": 0.906, "strong": 0.990}},
    "REVEL": {"col": "revel", "cuts": {"supporting": 0.644, "moderate": 0.773, "strong": 0.932}},
}
ORDER = ["current_reduced", "gating_right", "current_enhanced", "gating_left", "normal"]


def entry(p, v, npos=None, nneg=None):
    lo, hi = a2.ci(v)
    e = {"auroc": float(p), "lo": lo, "hi": hi}
    if npos is not None:
        e.update({"n_pos": int(npos), "n_neg": int(nneg)})
    return e


def span(tab, contrast, names=P):
    v = [tab[n][contrast]["auroc"] for n in names]
    return {"min": float(min(v)), "max": float(max(v)),
            "argmin": names[int(np.argmin(v))], "argmax": names[int(np.argmax(v))]}


def block(df, scores, contrasts, n=N_BOOT):
    """AUROC with residue bootstrap for every score and contrast on df.assay_class."""
    b = a2.Boot(df, n=n)
    tab, vec = {}, {}
    for name, col in scores.items():
        tab[name] = {}
        for cname, (pos, neg) in contrasts.items():
            p, v, npos, nneg = b.auc(col, pos, neg)
            tab[name][cname] = entry(p, v, npos, nneg)
            vec[(name, cname)] = (p, v)
    return tab, vec


def reclass(t, col):
    d = t.copy()
    d["assay_class"] = d[col]
    return d


# ------------------------------------------------------------------ within residue
def strata(t, col, pos, neg):
    """Per residue: AUROC of pos above neg and its van Elteren weight."""
    x = t[col].values.astype(float)
    cls = t.assay_class.values
    out = {}
    for r, idx in t.groupby("position").indices.items():
        xi, ci_ = x[idx], cls[idx]
        ok = ~np.isnan(xi)
        a = xi[ok & np.isin(ci_, pos)]
        b = xi[ok & np.isin(ci_, neg)]
        if len(a) == 0 or len(b) == 0:
            continue
        rk = stats.rankdata(np.concatenate([a, b]))
        auc = (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
        out[r] = (auc, len(a) * len(b) / (len(a) + len(b) + 1), len(a), len(b))
    return out


def within_residue(t, col, pos, neg, mult, residues):
    """Point estimate, bootstrap vector and counts. mult[b, j] = times residue j is drawn."""
    st = strata(t, col, pos, neg)
    if not st:
        return np.nan, np.full(mult.shape[0], np.nan), 0, 0, 0
    j = np.array([residues[r] for r in st])
    auc = np.array([v[0] for v in st.values()])
    w = np.array([v[1] for v in st.values()])
    point = float((auc * w).sum() / w.sum())
    m = mult[:, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (m * (auc * w)).sum(axis=1) / (m * w).sum(axis=1)
    return point, boot, len(st), int(sum(v[2] for v in st.values())), int(sum(v[3] for v in st.values()))


def main():
    t = pd.read_csv(os.path.join(DATA, "kcnq4_assay_table.csv"))
    syn = pd.read_csv(os.path.join(DATA, "kcnq4_synonymous_controls.csv"))
    t["esm1b_neg_llr"] = -t["esm1b_llr"]
    t["logofunc_path"] = 1.0 - t["logofunc_neutral"]
    t["logofunc_direction"] = t["logofunc_gof"] - t["logofunc_lof"]
    t["abs_dv"] = t.dv.abs()
    red = t.assay_class.eq("current_reduced")
    enh = t.assay_class.eq("current_enhanced")
    nor = t.assay_class.eq("normal")
    out = {"seed": SEED, "n_boot": N_BOOT}
    rows = []

    def keep(label, tab):
        for s, d in tab.items():
            for c, e in d.items():
                rows.append({"set": label, "score": s, "contrast": c, **e})

    # ============================================================ 1. size of the change
    t["size_class"] = t.assay_class
    t.loc[red & (t.current < 0.25), "size_class"] = "loss_near_total"
    t.loc[red & (t.current >= 0.25), "size_class"] = "loss_partial"
    d = reclass(t, "size_class")
    C = {"near_total_vs_normal": (["loss_near_total"], ["normal"]),
         "partial_vs_normal": (["loss_partial"], ["normal"]),
         "enhanced_vs_normal": (["current_enhanced"], ["normal"]),
         "reduced_vs_normal": (["loss_near_total", "loss_partial"], ["normal"]),
         "enhanced_vs_partial": (["current_enhanced"], ["loss_partial"]),
         "enhanced_vs_near_total": (["current_enhanced"], ["loss_near_total"])}
    scores = {**SC_DIR, "Rosetta": "Rosetta_sub", "Foldetta": "Foldetta_sub"}
    tab, vec = block(d, scores, C)
    keep("size", tab)
    pt = t[t.size_class == "loss_partial"]
    size = {"n": {"near_total": int((t.size_class == "loss_near_total").sum()),
                  "partial": int(len(pt)), "enhanced": int(enh.sum()),
                  "partial_current_min": float(pt.current.min()), "partial_current_max": float(pt.current.max()),
                  "partial_fold_min": float(1 / pt.current.max()), "partial_fold_max": float(1 / pt.current.min()),
                  "enhanced_fold_min": float(t[enh].current.min()), "enhanced_fold_max": float(t[enh].current.max()),
                  "near_total_median": float(t[t.size_class == "loss_near_total"].current.median())},
            "auroc": tab, "range": {c: span(tab, c) for c in C},
            "paired": {k: {s: a2.diff(vec[(s, a)], vec[(s, b)]) for s in scores}
                       for k, (a, b) in {"near_total_minus_partial": ("near_total_vs_normal", "partial_vs_normal"),
                                         "partial_minus_enhanced": ("partial_vs_normal", "enhanced_vs_normal"),
                                         "reduced_minus_enhanced": ("reduced_vs_normal", "enhanced_vs_normal"),
                                         "enhanced_minus_partial": ("enhanced_vs_normal", "partial_vs_normal")}.items()}}
    size["n_intervals_excluding_half_enhanced_vs_partial"] = int(sum(
        (tab[s]["enhanced_vs_partial"]["lo"] > 0.5) or (tab[s]["enhanced_vs_partial"]["hi"] < 0.5) for s in P))
    out["size"] = size

    # detection by size of the change, both sides, against variants close to wild type
    bins = [("below_0.05", -99, 0.05), ("0.05_to_0.25", 0.05, 0.25), ("0.25_to_0.54", 0.25, 0.545),
            ("0.54_to_0.8", 0.545, 0.8), ("1.25_to_1.5", 1.25, 1.5), ("1.5_to_2.08", 1.5, 2.08),
            ("2.08_to_3", 2.08, 3.0), ("3_or_more", 3.0, 99)]
    cur_only = red | enh | nor                      # leave out variants classed by a voltage shift
    t["bin_class"] = "other"
    t.loc[nor & t.current.between(0.8, 1.25), "bin_class"] = "reference"
    for name, lo, hi in bins:
        t.loc[cur_only & (t.current >= lo) & (t.current < hi), "bin_class"] = name
    d = reclass(t, "bin_class")
    CB = {name: ([name], ["reference"]) for name, _, _ in bins}
    tab, _ = block(d, SC, CB)
    keep("bins", tab)
    assert sum(int((t.bin_class == b[0]).sum()) for b in bins[:3]) == int(red.sum())
    out["bins"] = {"order": [b[0] for b in bins], "n": {b[0]: int((t.bin_class == b[0]).sum()) for b in bins},
                   "n_reference": int((t.bin_class == "reference").sum()),
                   "median_current": {b[0]: float(t[t.bin_class == b[0]].current.median()) for b in bins},
                   "auroc": tab, "range": {c: span(tab, c) for c in CB}}

    # sweep of the enhanced current threshold
    sweep = {}
    for thr in (1.5, 1.75, 2.0, 2.5, 3.0):
        t["sw"] = "other"
        t.loc[nor & (t.current < thr), "sw"] = "normal"
        t.loc[(nor | enh) & (t.current >= thr), "sw"] = "pos"
        tab, _ = block(reclass(t, "sw"), SC, {"pos_vs_normal": (["pos"], ["normal"])})
        sweep[str(thr)] = {"n_pos": int((t.sw == "pos").sum()), "n_neg": int((t.sw == "normal").sum()),
                           "scores": {s: tab[s]["pos_vs_normal"] for s in SC},
                           "range": span(tab, "pos_vs_normal")}
    out["sweep_enhanced"] = sweep

    # ============================================================ 2. within a residue
    rng = np.random.default_rng(SEED)
    res_list = np.sort(t.position.unique())
    residues = {r: j for j, r in enumerate(res_list)}
    draws = rng.integers(0, len(res_list), size=(N_BOOT, len(res_list)))
    mult = np.zeros((N_BOOT, len(res_list)), dtype=np.float32)
    np.add.at(mult, (np.repeat(np.arange(N_BOOT), len(res_list)), draws.ravel()), 1.0)
    d = reclass(t, "size_class")
    WR = {"reduced_vs_normal": (["loss_near_total", "loss_partial"], ["normal"]),
          "near_total_vs_normal": (["loss_near_total"], ["normal"]),
          "partial_vs_normal": (["loss_partial"], ["normal"]),
          "enhanced_vs_normal": (["current_enhanced"], ["normal"]),
          "right_vs_normal": (["gating_right"], ["normal"]),
          "left_vs_normal": (["gating_left"], ["normal"]),
          "enhanced_vs_reduced": (["current_enhanced"], ["loss_near_total", "loss_partial"]),
          "left_vs_right": (["gating_left"], ["gating_right"])}
    wr, wv = {}, {}
    for s, col in SC_DIR.items():
        wr[s] = {}
        for c, (pos, neg) in WR.items():
            p, v, nres, npos, nneg = within_residue(d, col, pos, neg, mult, residues)
            wr[s][c] = {**entry(p, v, npos, nneg), "residues": nres}
            wv[(s, c)] = (p, v)
    keep("within_residue", wr)
    out["within_residue"] = {
        "auroc": wr, "range": {c: span(wr, c) for c in WR},
        "paired": {"reduced_minus_enhanced": {s: a2.diff(wv[(s, "reduced_vs_normal")], wv[(s, "enhanced_vs_normal")])
                                              for s in SC},
                   "partial_minus_enhanced": {s: a2.diff(wv[(s, "partial_vs_normal")], wv[(s, "enhanced_vs_normal")])
                                              for s in SC},
                   "right_minus_left": {s: a2.diff(wv[(s, "right_vs_normal")], wv[(s, "left_vs_normal")])
                                        for s in SC}},
        "n_intervals_including_half": {c: int(sum(wr[s][c]["lo"] <= 0.5 <= wr[s][c]["hi"] for s in P)) for c in WR},
    }

    for k in ("right_minus_left", "reduced_minus_enhanced"):
        dd_ = out["within_residue"]["paired"][k]
        out["within_residue"][k + "_range"] = {
            "min": float(min(dd_[s_]["diff"] for s_ in P)), "max": float(max(dd_[s_]["diff"] for s_ in P)),
            "n_excluding_zero": int(sum(dd_[s_]["lo"] > 0 or dd_[s_]["hi"] < 0 for s_ in P)),
            "excluding_zero": [s_ for s_ in P if dd_[s_]["lo"] > 0 or dd_[s_]["hi"] < 0]}

    # a score that knows only the residue: the mean over the other substitutions there
    pos_only = {}
    B = a2.Boot(t, n=N_BOOT)
    CP = {"reduced_vs_normal": (["current_reduced"], ["normal"]),
          "enhanced_vs_normal": (["current_enhanced"], ["normal"]),
          "right_vs_normal": (["gating_right"], ["normal"]),
          "left_vs_normal": (["gating_left"], ["normal"])}
    for s, col in a2.PREDICTORS.items():
        g = t.groupby("position")[col]
        ssum, cnt = g.transform("sum"), g.transform("count")
        loo = (ssum - t[col].fillna(0)) / (cnt - t[col].notna().astype(int))
        t["_loo"] = loo.where((cnt - t[col].notna().astype(int)) > 0)
        B.df["_loo"] = t["_loo"].values
        pos_only[s] = {}
        for c, (pos, neg) in CP.items():
            po = B.auc("_loo", pos, neg)
            ow = B.auc(col, pos, neg)
            pos_only[s][c] = {"position": entry(po[0], po[1]), "own": entry(ow[0], ow[1]),
                              "own_minus_position": a2.diff((ow[0], ow[1]), (po[0], po[1]))}
    out["within_residue"]["position_only"] = pos_only
    out["within_residue"]["position_only_range"] = {
        c: {k: {"min": float(min(pos_only[s][c][k]["auroc"] for s in P)),
                "max": float(max(pos_only[s][c][k]["auroc"] for s in P))} for k in ("position", "own")}
        for c in CP}
    out["within_residue"]["own_minus_position_range"] = {
        c: {"min": float(min(pos_only[s][c]["own_minus_position"]["diff"] for s in P)),
            "max": float(max(pos_only[s][c]["own_minus_position"]["diff"] for s in P)),
            "n_excluding_zero": int(sum((pos_only[s][c]["own_minus_position"]["lo"] > 0) or
                                        (pos_only[s][c]["own_minus_position"]["hi"] < 0) for s in P))}
        for c in CP}

    # where the enhanced current variants lie
    e = t[enh]
    eres = set(e.position)
    at = t[t.position.isin(eres)]
    nb = at[at.assay_class == "normal"]
    stretches = [(72, 93), (156, 161), (556, 584)]
    out["enhanced_sites"] = {
        "n_variants": int(len(e)), "n_residues": int(len(eres)),
        "in_stretches": int(sum(e.position.between(a, b).sum() for a, b in stretches)),
        "stretch_residues": int(sum(b - a + 1 for a, b in stretches)),
        "stretch_residue_pct": float(100 * sum(b - a + 1 for a, b in stretches) / t.position.nunique()),
        "per_stretch": {f"{a}_{b}": int(e.position.between(a, b).sum()) for a, b in stretches},
        "normal_neighbours": int(len(nb)),
        "alphamissense_median_enhanced": float(e.alphamissense.median()),
        "alphamissense_median_neighbours": float(nb.alphamissense.median()),
        "alphamissense_median_normal_elsewhere": float(t[nor & ~t.position.isin(eres)].alphamissense.median()),
        "neighbours_pct_likely_pathogenic": float(100 * (nb.alphamissense >= 0.564).mean()),
        "enhanced_pct_likely_pathogenic": float(100 * (e.alphamissense >= 0.564).mean()),
        "residues_with_enhanced_and_reduced": int(len(eres & set(t[red].position))),
    }

    # ============================================================ 3. noise and reliable shifts
    sd = float(syn.dv.std())
    n_nc = int((nor | t.assay_class.isin(["gating_right", "gating_left"])).sum())
    tail = float(stats.norm.sf(10 / sd))
    gl, gr = t.assay_class.eq("gating_left"), t.assay_class.eq("gating_right")
    rel = (t.abs_dv - 2 * t.dv_sem) >= 10
    out["noise"] = {
        "synonymous_dv_sd": sd, "n_normal_current": n_nc,
        "expected_false_per_side": float(n_nc * tail), "expected_false_total": float(2 * n_nc * tail),
        "expected_false_at_observed_rate": float(n_nc * (syn.dv.abs() >= 10).mean()),
        "called_left": int(gl.sum()), "called_right": int(gr.sum()), "called_total": int((gl | gr).sum()),
        "reliable_left": int((gl & rel).sum()), "reliable_right": int((gr & rel).sum()),
        "ge15_left": int((gl & (t.abs_dv >= 15)).sum()), "ge15_right": int((gr & (t.abs_dv >= 15)).sum()),
    }
    seg_codes = pd.factorize(t.segment.values)[0]

    def seg_strat(dd, col, pos, neg, n=1000):
        """Within segment AUROC (van Elteren), residues resampled; as in a2."""
        b = a2.Boot(dd, n=n)
        x = dd[col].values.astype(float)
        cl = dd.assay_class.values
        sg = pd.factorize(dd.segment.values)[0]

        def f(idx):
            xi, ci_, si = x[idx], cl[idx], sg[idx]
            ok = ~np.isnan(xi)
            num = den = 0.0
            for s_ in np.unique(si):
                m = ok & (si == s_)
                a = xi[m & np.isin(ci_, pos)]
                bb = xi[m & np.isin(ci_, neg)]
                if len(a) == 0 or len(bb) == 0:
                    continue
                r = stats.rankdata(np.concatenate([a, bb]))
                auc_s = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(bb))
                w = len(a) * len(bb) / (len(a) + len(bb) + 1)
                num += w * auc_s
                den += w
            return num / den if den else np.nan
        p, lo, hi = b.stat(f)
        return {"auroc": p, "lo": lo, "hi": hi}

    margin = {}
    CV = {"right_vs_normal": (["gating_right"], ["normal"]), "left_vs_normal": (["gating_left"], ["normal"]),
          "left_vs_right": (["gating_left"], ["gating_right"])}
    for label, ok in {"reliable": rel, "ge15": t.abs_dv >= 15}.items():
        dd = t[~(gl | gr) | ok].reset_index(drop=True)
        tab, vec = block(dd, SC_DIR, CV)
        keep("shift_" + label, tab)
        ws = {s: seg_strat(dd, col, *CV["left_vs_right"]) for s, col in SC.items()}
        margin[label] = {"n_left": int((dd.assay_class == "gating_left").sum()),
                         "n_right": int((dd.assay_class == "gating_right").sum()),
                         "auroc": tab, "range": {c: span(tab, c) for c in CV},
                         "right_minus_left": {s: a2.diff(vec[(s, "right_vs_normal")], vec[(s, "left_vs_normal")])
                                              for s in SC},
                         "left_vs_right_within_segment": ws,
                         "left_vs_right_within_segment_range": {
                             "min": float(min(ws[s]["auroc"] for s in P)), "max": float(max(ws[s]["auroc"] for s in P)),
                             "lo_min": float(min(ws[s]["lo"] for s in P)), "hi_max": float(max(ws[s]["hi"] for s in P))}}
    out["shift_margin"] = margin

    # ============================================================ 4. co-expression with wild type
    t["co_class"] = "other"
    t.loc[nor, "co_class"] = "normal"
    t.loc[red & (t.co_current <= 0.77), "co_class"] = "loss_impaired"
    t.loc[red & (t.co_current > 0.77), "co_class"] = "loss_rescued"
    t.loc[enh & (t.co_current >= 2.08), "co_class"] = "enhanced_persists"
    t.loc[enh & (t.co_current < 2.08), "co_class"] = "enhanced_lost"
    CC = {"impaired_vs_normal": (["loss_impaired"], ["normal"]),
          "rescued_vs_normal": (["loss_rescued"], ["normal"]),
          "persisting_enhanced_vs_normal": (["enhanced_persists"], ["normal"]),
          "impaired_vs_rescued": (["loss_impaired"], ["loss_rescued"]),
          "persisting_enhanced_vs_impaired": (["enhanced_persists"], ["loss_impaired"])}
    tab, vec = block(reclass(t, "co_class"), SC_DIR, CC)
    keep("coexpression", tab)
    plp = t[t.clinvar_plp & red]
    co = {"n": {k: int(v) for k, v in t.co_class.value_counts().items()},
          "enhanced_ge_1.5": int((enh & (t.co_current >= 1.5)).sum()),
          "enhanced_ge_1.25": int((enh & (t.co_current >= 1.25)).sum()),
          "enhanced_below_1": int((enh & (t.co_current < 1.0)).sum()),
          "enhanced_co_median": float(t[enh].co_current.median()),
          "enhanced_spearman": float(stats.spearmanr(t[enh].current, t[enh].co_current)[0]),
          "right_persisting_10": int((gr & (t.co_dv >= 10)).sum()),
          "left_persisting_10": int((gl & (t.co_dv <= -10)).sum()),
          "left_co_current_median": float(t[gl].co_current.median()),
          "plp_reduced": int(len(plp)), "plp_reduced_impaired": int((plp.co_current <= 0.77).sum()),
          "plp_reduced_co_median": float(plp.co_current.median()), "plp_reduced_co_max": float(plp.co_current.max()),
          "alphamissense_pct_likely_pathogenic": {
              k: float(100 * (t[t.co_class == k].alphamissense >= 0.564).mean())
              for k in ["loss_impaired", "loss_rescued", "enhanced_persists"]},
          "auroc": tab, "range": {c: span(tab, c) for c in CC},
          "impaired_minus_persisting_enhanced": {
              s: a2.diff(vec[(s, "impaired_vs_normal")], vec[(s, "persisting_enhanced_vs_normal")]) for s in SC}}
    dco = reclass(t, "co_class")
    cw = {}
    for s_, col in SC.items():
        cw[s_] = {}
        for c_, (pos_, neg_) in {"impaired_vs_normal": (["loss_impaired"], ["normal"]),
                                 "persisting_enhanced_vs_normal": (["enhanced_persists"], ["normal"])}.items():
            p_, v_, nres_, npos_, nneg_ = within_residue(dco, col, pos_, neg_, mult, residues)
            cw[s_][c_] = {**entry(p_, v_, npos_, nneg_), "residues": nres_}
    keep("coexpression_within_residue", cw)
    co["within_residue"] = {"auroc": cw, "range": {c_: span(cw, c_) for c_ in
                                                   ("impaired_vs_normal", "persisting_enhanced_vs_normal")}}
    out["coexpression"] = co

    # ============================================================ 5. what a high score is worth
    altered = ~nor
    cal = {}
    for name, spec in THRESHOLDS.items():
        x = t[spec["col"]]
        cal[name] = {}
        for level, cut in spec["cuts"].items():
            flag = x >= cut
            sens = float(flag[altered].mean())
            fpr = float(flag[nor].mean())
            cal[name][level] = {
                "cut": cut, "flagged": int(flag.sum()), "flagged_normal": int((flag & nor).sum()),
                "flagged_altered": int((flag & altered).sum()),
                "pct_flagged_normal": float(100 * (flag & nor).sum() / flag.sum()),
                "pct_flagged_altered": float(100 * (flag & altered).sum() / flag.sum()),
                "pct_flagged_reduced": float(100 * (flag & red).sum() / flag.sum()),
                "pct_flagged_enhanced": float(100 * (flag & enh).sum() / flag.sum()),
                "lr_positive": sens / fpr if fpr else float("nan"),
                "pct_by_class": {k: float(100 * flag[t.assay_class == k].mean()) for k in ORDER},
                "n_by_class": {k: int(flag[t.assay_class == k].sum()) for k in ORDER}}
    cal["prevalence_altered_pct"] = float(100 * altered.mean())
    cal["foldx_reduced_pct_below_2"] = float(100 * (t[red].FoldX_sub < 2).mean())
    cal["foldx_near_total_pct_below_2"] = float(100 * (t[t.size_class == "loss_near_total"].FoldX_sub < 2).mean())
    out["calibration"] = cal

    # ============================================================ 6. LoGoFunc calls
    lg = t.dropna(subset=["logofunc_gof"])
    gof_call = lg[lg.logofunc_call == "gof"]
    gain = gof_call.assay_class.isin(["current_enhanced", "gating_left"])
    lgf = {"gof_calls": int(len(gof_call)), "gof_calls_gain_type": int(gain.sum()),
           "gof_calls_normal": int((gof_call.assay_class == "normal").sum()),
           "gof_calls_pct_gain_type": float(100 * gain.mean()),
           "gof_calls_pct_normal": float(100 * (gof_call.assay_class == "normal").mean()),
           "base_rate_gain_type_pct": float(100 * lg.assay_class.isin(["current_enhanced", "gating_left"]).mean()),
           "lof_share_of_non_neutral": {
               k: float(100 * (g.logofunc_call == "lof").sum() / (g.logofunc_call != "neutral").sum())
               for k, g in lg.groupby("assay_class")}}
    v = [lgf["lof_share_of_non_neutral"][k] for k in ORDER]
    lgf["lof_share_min"], lgf["lof_share_max"] = float(min(v)), float(max(v))

    # the within segment contrast with segments weighted by their number of pairs
    def pair_weighted(col, pos, neg):
        x = t[col].values.astype(float)
        cl = t.assay_class.values
        num = den = 0.0
        for s_ in np.unique(seg_codes):
            m = (seg_codes == s_) & ~np.isnan(x)
            a, b = x[m & np.isin(cl, pos)], x[m & np.isin(cl, neg)]
            if len(a) == 0 or len(b) == 0:
                continue
            r = stats.rankdata(np.concatenate([a, b]))
            num += r[:len(a)].sum() - len(a) * (len(a) + 1) / 2
            den += len(a) * len(b)
        return float(num / den)
    lgf["within_segment_pair_weighted"] = {
        "P(GoF)": pair_weighted("logofunc_gof", ["current_enhanced"], ["current_reduced"]),
        "direction": pair_weighted("logofunc_direction", ["current_enhanced"], ["current_reduced"])}
    out["logofunc"] = lgf

    # ============================================================ 7. variants with no ClinVar record
    nc = t[t.clinvar.isna()].reset_index(drop=True)
    tab, _ = block(nc, SC, {"reduced_vs_normal": (["current_reduced"], ["normal"]),
                            "enhanced_vs_normal": (["current_enhanced"], ["normal"])})
    keep("no_clinvar_record", tab)
    out["no_clinvar"] = {"n_removed": int(t.clinvar.notna().sum()), "n": int(len(nc)), "auroc": tab,
                         "range": {c: span(tab, c) for c in ["reduced_vs_normal", "enhanced_vs_normal"]}}

    # ============================================================ 8. the assay itself
    gain_t = t.assay_class.isin(["current_enhanced", "gating_left"])
    out["assay"] = {
        "n_cells_median": float(t.n_cells.median()), "n_cells_min": int(t.n_cells.min()),
        "n_cells_median_by_class": {k: float(v) for k, v in t.groupby("assay_class").n_cells.median().items()},
        "clinvar_records": int(t.clinvar.notna().sum()),
        "gain_type_with_clinvar_record": int((gain_t & t.clinvar.notna()).sum()),
        "vus": int((t.clinvar == "Uncertain significance").sum()),
        "vus_reduced": int(((t.clinvar == "Uncertain significance") & red).sum()),
        "vus_normal": int(((t.clinvar == "Uncertain significance") & nor).sum()),
    }

    json.dump(out, open(os.path.join(RES, "kcnq4_followup.json"), "w"), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "kcnq4_followup_auroc.csv"), index=False)

    # ------------------------------------------------------------------ console summary
    r2 = lambda e: f"{e['auroc']:.2f} ({e['lo']:.2f} to {e['hi']:.2f})"
    print("size:", size["n"])
    for s in list(P) + ["FoldX", "Rosetta", "Foldetta", "LoGoFunc direction"]:
        a = size["auroc"][s]
        print(f"  {s:20s} near total {r2(a['near_total_vs_normal'])}  partial {r2(a['partial_vs_normal'])}  "
              f"enhanced {r2(a['enhanced_vs_normal'])}  enh>partial {r2(a['enhanced_vs_partial'])}")
    print("bins n:", out["bins"]["n"], "reference", out["bins"]["n_reference"])
    for s in ["AlphaMissense", "FoldX"]:
        print(f"  {s}:", {b: round(out['bins']['auroc'][s][b]['auroc'], 2) for b in out["bins"]["order"]})
    print("sweep:", {k: (v["n_pos"], round(v["scores"]["AlphaMissense"]["auroc"], 2),
                         round(v["scores"]["FoldX"]["auroc"], 2)) for k, v in sweep.items()})
    print("within residue:")
    for c in WR:
        print(f"  {c:22s}", {s: r2(wr[s][c]) for s in ["AlphaMissense", "REVEL", "FoldX", "LoGoFunc direction"]},
              "range", {k: round(x, 2) if isinstance(x, float) else x for k, x in out["within_residue"]["range"][c].items()},
              "residues", wr["AlphaMissense"][c]["residues"], wr["AlphaMissense"][c]["n_pos"], wr["AlphaMissense"][c]["n_neg"])
    print("position only:", json.dumps(out["within_residue"]["position_only_range"]),
          json.dumps(out["within_residue"]["own_minus_position_range"]))
    print("enhanced sites:", out["enhanced_sites"])
    print("noise:", out["noise"])
    for k, m in margin.items():
        print(f"shift {k}: n", m["n_left"], m["n_right"], "range", {c: (round(v['min'], 2), round(v['max'], 2))
                                                                    for c, v in m["range"].items()},
              "within segment", m["left_vs_right_within_segment_range"])
    print("coexpression n:", co["n"], {k: co[k] for k in co if k not in ("n", "auroc", "range", "impaired_minus_persisting_enhanced")})
    print("  range:", {c: (round(v['min'], 2), round(v['max'], 2)) for c, v in co["range"].items()})
    print("  FoldX:", {c: r2(co["auroc"]["FoldX"][c]) for c in CC})
    print("calibration:", json.dumps(cal)[:1800])
    print("logofunc:", lgf)
    print("no clinvar:", out["no_clinvar"]["n_removed"], out["no_clinvar"]["range"])


if __name__ == "__main__":
    main()
