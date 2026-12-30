"""Additional analyses of the three potassium channel assays.

Reads only the supplementary tables of the manuscript (../../supplement/*.csv) and writes
results/channels.json plus the proposed supplementary tables in tables/.

Run from this folder:  python3 b1_channels.py

Conventions follow the manuscript. Scores are oriented so that higher means more predicted
damage. AUROC counts ties as half. Residues are combined with van Elteren weights ab/(a+b+1).
Intervals are 2.5th and 97.5th percentiles over residue bootstrap samples: positions are drawn
with replacement and every substitution at a drawn position enters with its multiplicity.
Eligibility of a residue is fixed on the observed data before resampling.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices
from scipy.stats import norm, rankdata, mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SUP = BASE / "supplement"
RES = HERE.parent / "results"
TAB = HERE.parent / "tables"
RES.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
SEED = 20261223
B = 5000
PRED = ["AlphaMissense", "LoGoFunc", "REVEL", "MutPred2", "ESM-1b", "CADD", "PrimateAI"]
B62 = substitution_matrices.load("BLOSUM62")

G_AA = "SRLPTAVGIFYCHQNKDEMW"
G_ROWS = """110 145 74 58 99 124 56 142 155 144 112 89 68 46 121 65 80 135 177
102 103 71 112 96 125 97 97 77 180 29 43 86 26 96 54 91 101
98 92 96 32 138 5 22 36 198 99 113 153 107 172 138 15 61
38 27 68 42 95 114 110 169 77 76 91 103 108 93 87 147
58 69 59 89 103 92 149 47 42 65 78 85 65 81 128
64 60 94 113 112 195 86 91 111 106 126 107 84 148
109 29 50 55 192 84 96 133 97 152 121 21 88
135 153 147 159 98 87 80 127 94 98 127 184
21 33 198 94 109 149 102 168 134 10 61
22 205 100 116 158 102 177 140 28 40
194 83 99 143 85 160 122 36 37
174 154 139 202 154 170 196 215
24 68 32 81 40 87 115
46 53 61 29 101 130
94 23 42 142 174
101 56 95 110
45 160 181
126 152
67""".split("\n")
GRANTHAM = {}
for _i, _row in enumerate(G_ROWS):
    for _j, _v in enumerate(map(int, _row.split())):
        GRANTHAM[(G_AA[_i], G_AA[_i + 1 + _j])] = GRANTHAM[(G_AA[_i + 1 + _j], G_AA[_i])] = _v


# ----------------------------------------------------------------------------- statistics
def auroc(pos, neg):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


class Panel:
    """One assay: a frame with `position`, score columns and boolean class masks."""

    def __init__(self, frame, positions=None, seed=SEED):
        self.d = frame.reset_index(drop=True)
        self.pos = np.array(sorted(self.d.position.unique()) if positions is None else positions)
        self.index = {p: i for i, p in enumerate(self.pos)}
        self.pidx = self.d.position.map(self.index).to_numpy()
        rng = np.random.default_rng(seed)
        self.M = rng.multinomial(len(self.pos), np.ones(len(self.pos)) / len(self.pos), size=B)

    # -- within residue -----------------------------------------------------------------
    def parts(self, score, a, b, keep=None):
        """Per residue van Elteren weight and AUROC as vectors over self.pos."""
        w = np.zeros(len(self.pos))
        v = np.zeros(len(self.pos))
        n_a = n_b = pairs = 0
        s = self.d[score].to_numpy(float)
        ok = ~np.isnan(s)
        for p, g in self.d.groupby("position").indices.items():
            if keep is not None and p not in keep:
                continue
            g = g[ok[g]]
            x, y = s[g][a[g]], s[g][b[g]]
            if len(x) and len(y):
                i = self.index[p]
                w[i] = len(x) * len(y) / (len(x) + len(y) + 1)
                v[i] = auroc(x, y)
                n_a += len(x)
                n_b += len(y)
                pairs += len(x) * len(y)
        return w, v, dict(residues=int((w > 0).sum()), n_first=n_a, n_second=n_b, pairs=pairs)

    def within(self, score, a, b, keep=None):
        w, v, n = self.parts(score, a, b, keep)
        if w.sum() == 0:
            return None, None, n
        est = float((w * v).sum() / w.sum())
        den = (self.M * w).sum(1)
        boot = np.where(den > 0, (self.M * w * v).sum(1) / np.where(den > 0, den, 1), np.nan)
        return est, boot, n

    # -- pooled, with residue multiplicities -----------------------------------------------
    def pooled(self, score, a, b):
        s = self.d[score].to_numpy(float)
        use = (a | b) & ~np.isnan(s)
        s, y, pi = s[use], a[use], self.pidx[use]
        if y.sum() == 0 or (~y).sum() == 0:
            return None, None, dict(n_first=int(y.sum()), n_second=int((~y).sum()))
        est = auroc(s[y], s[~y])
        order = np.argsort(s, kind="mergesort")
        s, y, pi = s[order], y[order], pi[order]
        starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
        boot = np.empty(B)
        for lo in range(0, B, 500):
            W = self.M[lo:lo + 500][:, pi].astype(float)
            pg = np.add.reduceat(W * y, starts, axis=1)
            ng = np.add.reduceat(W * ~y, starts, axis=1)
            below = np.cumsum(ng, axis=1) - ng
            den = pg.sum(1) * ng.sum(1)
            boot[lo:lo + 500] = np.where(den > 0, (pg * (below + 0.5 * ng)).sum(1) / np.where(den > 0, den, 1), np.nan)
        return float(est), boot, dict(n_first=int(y.sum()), n_second=int((~y).sum()))


def ci(boot):
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def pack(est, boot, extra=None):
    if est is None:
        return None
    lo, hi = ci(boot)
    out = dict(est=round(est, 4), lo=round(lo, 4), hi=round(hi, 4))
    if extra:
        out.update(extra)
    return out


def diff(e1, b1, e2, b2):
    """First minus second on shared resamples."""
    d = b1 - b2
    lo, hi = ci(d)
    return dict(est=round(e1 - e2, 4), lo=round(lo, 4), hi=round(hi, 4))


def icc(x, g):
    f = pd.DataFrame({"x": x, "g": g}).dropna()
    grp = f.groupby("g").x
    k, n, a = grp.size(), len(f), grp.ngroups
    msb = (k * (grp.mean() - f.x.mean()) ** 2).sum() / (a - 1)
    msw = ((f.x - grp.transform("mean")) ** 2).sum() / (n - a)
    k0 = (n - (k ** 2).sum() / n) / (a - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def add_matrix_scores(frame, wt, mt):
    frame["BLOSUM62"] = [-B62[a][b] for a, b in zip(wt, mt)]
    frame["Grantham"] = [GRANTHAM.get((a, b), np.nan) for a, b in zip(wt, mt)]
    return frame


# ----------------------------------------------------------------------------- data
q4 = pd.read_csv(SUP / "Table_S2_kcnq4_assay_variants.csv")
q4 = add_matrix_scores(q4, q4.variant.str[0], q4.variant.str[-1])
q4["AlphaMissense"], q4["LoGoFunc"], q4["REVEL"] = q4.alphamissense, 1 - q4.logofunc_neutral, q4.revel
q4["MutPred2"], q4["ESM-1b"], q4["CADD"], q4["PrimateAI"] = q4.mutpred2, -q4.esm1b_llr, q4.cadd_phred, q4.primateai
KQ4 = Panel(q4, positions=list(range(1, 696)))
c4 = q4.assay_class.to_numpy()
Q4 = dict(normal=c4 == "normal", reduced=c4 == "current_reduced", enhanced=c4 == "current_enhanced",
          right=c4 == "gating_right", left=c4 == "gating_left",
          near_total=(q4.size_class == "loss_near_total").to_numpy(), partial=(q4.size_class == "loss_partial").to_numpy())

h2 = pd.read_csv(SUP / "Table_S10a_kcnh2_variants.csv")
h2["position"] = h2.h2_position
h2 = add_matrix_scores(h2, h2.h2_variant.str[0], h2.h2_variant.str[-1])
h2["AlphaMissense"], h2["LoGoFunc"], h2["REVEL"] = h2.h2_alphamissense, 1 - h2.h2_logofunc_neutral, h2.h2_revel
h2["MutPred2"], h2["ESM-1b"], h2["CADD"], h2["PrimateAI"] = h2.h2_mutpred2, -h2.h2_esm1b_llr, h2.h2_cadd_phred, h2.h2_primateai
KH2 = Panel(h2)
b2 = h2.h2_current_bin.to_numpy()
H2 = dict(low=b2 == "low", ref=b2 == "reference", high=b2 == "high")

q1all = pd.read_csv(SUP / "Table_S9a_kcnq1.csv", low_memory=False)
q1all["position"] = q1all.q1_position
q1all = add_matrix_scores(q1all, q1all.q1_mutation.str[0], q1all.q1_mutation.str[-1])
q1all["AlphaMissense"], q1all["LoGoFunc"], q1all["REVEL"] = q1all.q1_alphamissense, q1all.q1_logofunc_path, q1all.q1_revel
q1all["MutPred2"], q1all["ESM-1b"], q1all["CADD"], q1all["PrimateAI"] = (
    q1all.q1_mutpred2, q1all.q1_esm1b_neg_llr, q1all.q1_cadd_phred, q1all.q1_primateai)
q1m = q1all[q1all.q1_snvs.notna()].copy()            # seven predictor panel (single nucleotide substitutions)
q1x = q1all[q1all.q1_alphamissense.notna()].copy()   # extended AlphaMissense panel
KQ1M, KQ1X = Panel(q1m), Panel(q1x)


def q1masks(f):
    c = f.q1_assay_class.to_numpy()
    strict_high = f.q1_strict_high.astype(bool).to_numpy()
    upper = (f.q1_function_score + 2 * f.q1_function_score_sem).to_numpy()
    return dict(low=np.isin(c, ["low", "partial"]), ref=c == "normal", high=c == "high",
                loss=c == "low", partial=c == "partial", strict_high=strict_high,
                strict_low=np.isin(c, ["low", "partial"]) & (upper < 0.580),
                strict_partial=(c == "partial") & (upper < 0.580),
                motif=f.q1_position.between(659, 665).to_numpy())


Q1M, Q1X = q1masks(KQ1M.d), q1masks(KQ1X.d)
OUT = {"settings": dict(seed=SEED, bootstrap_draws=B)}

# ----------------------------------------------------------------------------- A. substitution matrix baseline
print("A. baseline")
rows = []


def baseline(panel, masks, first, second, label, predictors):
    block = {}
    eb, bb, n = panel.within("BLOSUM62", masks[first], masks[second])
    eg, bg, _ = panel.within("Grantham", masks[first], masks[second])
    block["BLOSUM62"] = pack(eb, bb, n)
    block["Grantham"] = pack(eg, bg)
    pb, pbb, _ = panel.pooled("BLOSUM62", masks[first], masks[second])
    block["BLOSUM62_pooled"] = pack(pb, pbb)
    for p in predictors:
        e, b, n_p = panel.within(p, masks[first], masks[second])
        # paired difference on the substitutions that this predictor scores
        scored = ~np.isnan(panel.d[p].to_numpy(float))
        eb_p, bb_p, _ = panel.within("BLOSUM62", masks[first] & scored, masks[second] & scored)
        pe, pbo, _ = panel.pooled(p, masks[first], masks[second])
        block[p] = pack(e, b, n_p)
        block[p]["minus_BLOSUM62"] = diff(e, b, eb_p, bb_p)
        block[p]["pooled"] = pack(pe, pbo)
        rows.append(dict(assay=label, contrast=f"{first}_vs_{second}", score=p, within=e, lo=block[p]["lo"], hi=block[p]["hi"],
                         minus_blosum62=block[p]["minus_BLOSUM62"]["est"], d_lo=block[p]["minus_BLOSUM62"]["lo"],
                         d_hi=block[p]["minus_BLOSUM62"]["hi"], pooled=pe, **n_p))
    for m in ("BLOSUM62", "Grantham"):
        rows.append(dict(assay=label, contrast=f"{first}_vs_{second}", score=m, within=block[m]["est"], lo=block[m]["lo"],
                         hi=block[m]["hi"], pooled=pb if m == "BLOSUM62" else np.nan, **n))
    return block


A = {}
for cls in ("reduced", "near_total", "partial", "enhanced", "right", "left"):
    A[f"KCNQ4_{cls}"] = baseline(KQ4, Q4, cls, "normal", "KCNQ4", PRED)
for cls in ("low", "high"):
    A[f"KCNH2_{cls}"] = baseline(KH2, H2, cls, "ref", "KCNH2", PRED)
    A[f"KCNQ1_matched_{cls}"] = baseline(KQ1M, Q1M, cls, "ref", "KCNQ1 matched", PRED)
    A[f"KCNQ1_extended_{cls}"] = baseline(KQ1X, Q1X, cls, "ref", "KCNQ1 extended", ["AlphaMissense"])
OUT["baseline"] = A
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S14_substitution_matrix_baseline.csv", index=False)

# ----------------------------------------------------------------------------- B. variance between residues
print("B. variance split")
V = {"KCNQ4": {p: round(icc(q4[p], q4.position), 3) for p in PRED + ["BLOSUM62"]}}
V["KCNQ4"]["current"] = round(icc(q4.current, q4.position), 3)
V["KCNQ4"]["log_current"] = round(icc(np.log(q4.current.clip(lower=0.01)), q4.position), 3)
V["KCNH2"] = {p: round(icc(h2[p], h2.position), 3) for p in PRED + ["BLOSUM62"]}
V["KCNH2"]["current"] = round(icc(h2.h2_current, h2.position), 3)
V["KCNQ1_matched"] = {p: round(icc(q1m[p], q1m.position), 3) for p in PRED + ["BLOSUM62"]}
V["KCNQ1_matched"]["function"] = round(icc(q1m.q1_function_score, q1m.position), 3)
V["KCNQ1_extended"] = {"AlphaMissense": round(icc(q1x.AlphaMissense, q1x.position), 3),
                       "BLOSUM62": round(icc(q1x.BLOSUM62, q1x.position), 3),
                       "function": round(icc(q1x.q1_function_score, q1x.position), 3)}
OUT["variance_between_residues"] = V

# ----------------------------------------------------------------------------- C. effect of the controls in all assays
print("C. control effect")
rows = []


def control_effect(panel, masks, first, second, label, predictors):
    block = {}
    for p in predictors:
        s = ~np.isnan(panel.d[p].to_numpy(float))
        a, b = masks[first] & s, masks[second] & s
        pos_a, pos_b = set(panel.d.position[a]), set(panel.d.position[b])
        elig = panel.d.position.isin(pos_a & pos_b).to_numpy()
        e_all, b_all, n_all = panel.pooled(p, a, b)
        e_fix, b_fix, n_fix = panel.pooled(p, a & elig, b)             # altered group restricted, all controls
        e_pool, b_pool, n_pool = panel.pooled(p, a & elig, b & elig)   # same altered group, controls at those residues
        e_in, b_in, n_in = panel.within(p, a, b)
        block[p] = dict(all=pack(e_all, b_all, n_all), altered_fixed=pack(e_fix, b_fix, n_fix),
                        eligible_pool=pack(e_pool, b_pool, n_pool), within=pack(e_in, b_in, n_in),
                        swap=diff(e_pool, b_pool, e_fix, b_fix), within_minus_all=diff(e_in, b_in, e_all, b_all))
        rows.append(dict(assay=label, contrast=f"{first}_vs_{second}", score=p, all=e_all, altered_fixed=e_fix,
                         eligible_pool=e_pool, within=e_in, swap=block[p]["swap"]["est"], swap_lo=block[p]["swap"]["lo"],
                         swap_hi=block[p]["swap"]["hi"], within_minus_all=block[p]["within_minus_all"]["est"],
                         wma_lo=block[p]["within_minus_all"]["lo"], wma_hi=block[p]["within_minus_all"]["hi"],
                         residues=n_in["residues"], altered=n_in["n_first"], controls=n_in["n_second"]))
    return block


C = {}
for cls in ("reduced", "enhanced"):
    C[f"KCNQ4_{cls}"] = control_effect(KQ4, Q4, cls, "normal", "KCNQ4", PRED)
for cls in ("low", "high"):
    C[f"KCNH2_{cls}"] = control_effect(KH2, H2, cls, "ref", "KCNH2", PRED)
    C[f"KCNQ1_matched_{cls}"] = control_effect(KQ1M, Q1M, cls, "ref", "KCNQ1 matched", PRED)
    C[f"KCNQ1_extended_{cls}"] = control_effect(KQ1X, Q1X, cls, "ref", "KCNQ1 extended", ["AlphaMissense"])
OUT["control_effect"] = C
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S15_control_effect.csv", index=False)

# ----------------------------------------------------------------------------- D. without class boundaries
print("D. threshold free")


def concordance(panel, score, value, lo, hi, sign):
    """Share of same residue pairs, both with value in [lo, hi], in which the substitution further from
    wild type (sign=+1: larger value; sign=-1: smaller value) has the higher score. Pair weighted."""
    s = panel.d[score].to_numpy(float)
    x = panel.d[value].to_numpy(float)
    use = ~np.isnan(s) & (x >= lo) & (x <= hi)
    num = np.zeros(len(panel.pos))
    den = np.zeros(len(panel.pos))
    for p, g in panel.d.groupby("position").indices.items():
        g = g[use[g]]
        if len(g) < 2:
            continue
        i, j = np.triu_indices(len(g), 1)
        dx = sign * (x[g][i] - x[g][j])
        ds = s[g][i] - s[g][j]
        keep = dx != 0
        if keep.any():
            c = np.where(ds[keep] == 0, 0.5, (np.sign(ds[keep]) == np.sign(dx[keep])).astype(float))
            num[panel.index[p]], den[panel.index[p]] = c.sum(), keep.sum()
    est = num.sum() / den.sum()
    d = (panel.M * den).sum(1)
    boot = (panel.M * num).sum(1) / np.where(d > 0, d, np.nan)
    return float(est), boot, dict(residues=int((den > 0).sum()), pairs=int(den.sum()))


D = {"KCNQ4": {}, "KCNQ1_extended": {}}
rows = []
for p in PRED + ["BLOSUM62"]:
    eu, bu, nu = concordance(KQ4, p, "current", 1.0, 99, +1)
    ed, bd, nd = concordance(KQ4, p, "current", -9, 1.0, -1)
    D["KCNQ4"][p] = dict(above=pack(eu, bu, nu), below=pack(ed, bd, nd), below_minus_above=diff(ed, bd, eu, bu))
    rows.append(dict(assay="KCNQ4", score=p, above=eu, above_lo=ci(bu)[0], above_hi=ci(bu)[1], below=ed,
                     below_lo=ci(bd)[0], below_hi=ci(bd)[1], residues_above=nu["residues"], pairs_above=nu["pairs"],
                     residues_below=nd["residues"], pairs_below=nd["pairs"]))
for p in ["AlphaMissense", "BLOSUM62"]:
    eu, bu, nu = concordance(KQ1X, p, "q1_function_score", 1.0, 99, +1)
    ed, bd, nd = concordance(KQ1X, p, "q1_function_score", -99, 1.0, -1)
    D["KCNQ1_extended"][p] = dict(above=pack(eu, bu, nu), below=pack(ed, bd, nd), below_minus_above=diff(ed, bd, eu, bu))
    rows.append(dict(assay="KCNQ1 extended", score=p, above=eu, above_lo=ci(bu)[0], above_hi=ci(bu)[1], below=ed,
                     below_lo=ci(bd)[0], below_hi=ci(bd)[1], residues_above=nu["residues"], pairs_above=nu["pairs"],
                     residues_below=nd["residues"], pairs_below=nd["pairs"]))
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S16a_no_class_boundaries.csv", index=False)


def concordance_by_gap(panel, score, x, side, lo, hi, gap_lo, gap_hi):
    """Concordance of same residue pairs on one side of wild type, for pairs whose measured
    difference lies in (gap_lo, gap_hi]. x is the measurement on the scale on which wild type is 0
    (log2 current ratio for KCNQ4, score minus one for KCNQ1). side=+1 keeps pairs with both
    members in (lo, hi] above wild type; side=-1 keeps the mirror image [-hi, -lo) below it.
    The member further from wild type counts as concordant when it has the higher score."""
    s = panel.d[score].to_numpy(float)
    v = side * x
    use = ~np.isnan(s) & ~np.isnan(v) & (v > lo) & (v <= hi)
    num = np.zeros(len(panel.pos))
    den = np.zeros(len(panel.pos))
    for p, g in panel.d.groupby("position").indices.items():
        g = g[use[g]]
        if len(g) < 2:
            continue
        i, j = np.triu_indices(len(g), 1)
        dx = v[g][i] - v[g][j]
        ds = s[g][i] - s[g][j]
        keep = (np.abs(dx) > gap_lo) & (np.abs(dx) <= gap_hi)
        if keep.any():
            c = np.where(ds[keep] == 0, 0.5, (np.sign(ds[keep]) == np.sign(dx[keep])).astype(float))
            num[panel.index[p]], den[panel.index[p]] = c.sum(), keep.sum()
    if den.sum() == 0:
        return np.nan, np.full(len(panel.M), np.nan), dict(residues=0, pairs=0)
    d = (panel.M * den).sum(1)
    boot = (panel.M * num).sum(1) / np.where(d > 0, d, np.nan)
    return float(num.sum() / den.sum()), boot, dict(residues=int((den > 0).sum()), pairs=int(den.sum()))


# The comparison above treats every pair below wild type alike, although a pair below wild type can
# differ by a hundredfold and a pair above it by fivefold at most. Here both sides are limited to the
# same window and pairs are grouped by the size of their measured difference.
D["matched_magnitude"] = {}
rows = []
with np.errstate(invalid="ignore", divide="ignore"):
    x4 = np.log2(np.where(q4.current.to_numpy(float) > 0, q4.current.to_numpy(float), np.nan))
x1 = KQ1X.d.q1_function_score.to_numpy(float) - 1.0
GAPS4 = [(0.0, np.inf, "any"), (0.0, np.log2(1.5), "up to 1.5 fold"), (np.log2(1.5), np.inf, "above 1.5 fold"),
         (1.0, np.inf, "above 2 fold")]
GAPS1 = [(0.0, np.inf, "any"), (0.0, 0.25, "up to 0.25"), (0.25, np.inf, "above 0.25")]
for assay, panel, x, window, gaps, scores in (
        ("KCNQ4", KQ4, x4, np.log2(5.0), GAPS4, PRED + ["BLOSUM62"]),
        ("KCNQ1 extended", KQ1X, x1, 0.5, GAPS1, ["AlphaMissense", "BLOSUM62"])):
    D["matched_magnitude"][assay] = {"window": float(window)}
    for p in scores:
        D["matched_magnitude"][assay][p] = {}
        for g_lo, g_hi, label in gaps:
            eu, bu, nu = concordance_by_gap(panel, p, x, +1, 0.0, window, g_lo, g_hi)
            ed, bd, nd = concordance_by_gap(panel, p, x, -1, 0.0, window, g_lo, g_hi)
            D["matched_magnitude"][assay][p][label] = dict(
                above=pack(eu, bu, nu), below=pack(ed, bd, nd), below_minus_above=diff(ed, bd, eu, bu))
            rows.append(dict(assay=assay, score=p, difference_between_pair=label, above=eu, above_lo=ci(bu)[0],
                             above_hi=ci(bu)[1], below=ed, below_lo=ci(bd)[0], below_hi=ci(bd)[1],
                             below_minus_above=ed - eu, difference_lo=ci(bd - bu)[0], difference_hi=ci(bd - bu)[1],
                             residues_above=nu["residues"], pairs_above=nu["pairs"],
                             residues_below=nd["residues"], pairs_below=nd["pairs"]))
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S16c_matched_magnitude.csv", index=False)

# boundary sweep and stricter controls, enhanced current against normal at the same residue
cur = q4.current.to_numpy(float)
ne = Q4["normal"] | Q4["enhanced"]
sweep = {}
rows = []
for cut in (1.3, 1.5, 1.75, 2.08, 2.5, 3.0):
    first = ne & (cur >= cut) if cut != 2.08 else Q4["enhanced"]
    second = Q4["normal"] & (cur < cut)
    sweep[str(cut)] = {}
    for p in PRED:
        e, b, n = KQ4.within(p, first, second)
        pe, pb, _ = KQ4.pooled(p, first, second)
        sweep[str(cut)][p] = dict(within=pack(e, b, n), pooled=pack(pe, pb))
        rows.append(dict(boundary=cut, score=p, within=e, lo=ci(b)[0], hi=ci(b)[1], pooled=pe, **n))
D["boundary_sweep"] = sweep
strict = Q4["normal"] & (cur >= 0.8) & (cur <= 1.25)
D["strict_controls"] = {}
for p in PRED:
    e, b, n = KQ4.within(p, Q4["enhanced"], strict)
    D["strict_controls"][p] = pack(e, b, n)
    rows.append(dict(boundary="2.08, controls 0.8 to 1.25", score=p, within=e, lo=ci(b)[0], hi=ci(b)[1], pooled=np.nan, **n))
at_e = q4.position.isin(set(q4.position[Q4["enhanced"]])).to_numpy()
D["controls_at_enhancement_sites"] = dict(
    n=int((Q4["normal"] & at_e).sum()), median_current=round(float(np.median(cur[Q4["normal"] & at_e])), 3),
    median_current_elsewhere=round(float(np.median(cur[Q4["normal"] & ~at_e])), 3),
    share_at_or_above_1_5=round(float((cur[Q4["normal"] & at_e] >= 1.5).mean()), 3),
    share_at_or_above_1_5_elsewhere=round(float((cur[Q4["normal"] & ~at_e] >= 1.5).mean()), 3))
sem = q4.current_sem.to_numpy(float)
co = q4.co_current.to_numpy(float)
elig_e = Q4["enhanced"] & q4.position.isin(set(q4.position[Q4["normal"]])).to_numpy()
D["label_margins"] = dict(eligible_enhanced=int(elig_e.sum()),
                          within_two_se_of_boundary=int((elig_e & (cur - 2 * sem < 2.08)).sum()),
                          secure_by_two_se=int((elig_e & (cur - 2 * sem >= 2.08)).sum()),
                          persistent_with_wild_type=int((elig_e & (co >= 2.08)).sum()))
OUT["no_class_boundaries"] = D
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S16b_boundary_sweep.csv", index=False)

# ----------------------------------------------------------------------------- E. inverse signal
print("E. inverse signal")
E = {}
site_mean = q4.groupby("position").AlphaMissense.mean()
eligible = sorted(set(q4.position[Q4["enhanced"]]) & set(q4.position[Q4["normal"]]))
rows = []
for cut in (0.80, 0.85, 0.90, 0.95):
    high = {p for p in eligible if site_mean[p] >= cut}
    low = set(eligible) - high
    E[f"cut_{cut:.2f}"] = dict(residues_high=len(high), residues_other=len(low))
    for p in PRED + ["BLOSUM62"]:
        eh, bh, nh = KQ4.within(p, Q4["enhanced"], Q4["normal"], keep=high)
        eo, bo, no = KQ4.within(p, Q4["enhanced"], Q4["normal"], keep=low)
        E[f"cut_{cut:.2f}"][p] = dict(high=pack(eh, bh, nh), other=pack(eo, bo, no), other_minus_high=diff(eo, bo, eh, bh))
        if cut == 0.90:
            rows.append(dict(score=p, high_scoring=eh, h_lo=ci(bh)[0], h_hi=ci(bh)[1], other=eo, o_lo=ci(bo)[0], o_hi=ci(bo)[1],
                             difference=eo - eh, d_lo=E["cut_0.90"][p]["other_minus_high"]["lo"],
                             d_hi=E["cut_0.90"][p]["other_minus_high"]["hi"], pairs_high=nh["pairs"], pairs_other=no["pairs"]))
# the same split for reduced current, as the comparison
elig_r = sorted(set(q4.position[Q4["reduced"]]) & set(q4.position[Q4["normal"]]))
hr = {p for p in elig_r if site_mean[p] >= 0.90}
E["reduced_cut_0.90"] = {}
for p in PRED:
    eh, bh, nh = KQ4.within(p, Q4["reduced"], Q4["normal"], keep=hr)
    eo, bo, no = KQ4.within(p, Q4["reduced"], Q4["normal"], keep=set(elig_r) - hr)
    E["reduced_cut_0.90"][p] = dict(high=pack(eh, bh, nh), other=pack(eo, bo, no))
# trend without a cut: per residue AUROC against the residue's mean score
w, v, _ = KQ4.parts("AlphaMissense", Q4["enhanced"], Q4["normal"])
idx = np.flatnonzero(w > 0)
means = np.array([site_mean[KQ4.pos[i]] for i in idx])
rho = spearmanr(means, v[idx])
rng = np.random.default_rng(SEED + 1)
perm = np.array([spearmanr(means, rng.permutation(v[idx])).statistic for _ in range(20000)])
E["trend"] = dict(residues=len(idx), spearman=round(float(rho.statistic), 3),
                  permutation_p_two_sided=round(float((np.abs(perm) >= abs(rho.statistic)).mean()), 4))
s8 = pd.read_csv(SUP / "Table_S8_controls.csv")
own = s8[s8.control_analysis.str.contains("own_minus_fixed", na=False)]
E["own_minus_residue_mean"] = {r.control_contrast + ":" + r.control_score: dict(est=round(r.estimate, 4), lo=round(r.lo, 4), hi=round(r.hi, 4))
                               for r in own.itertuples()}
E["enhanced_substitutions"] = sorted(q4.variant[Q4["enhanced"]].tolist(), key=lambda s: int(s[1:-1]))
OUT["inverse_signal"] = E
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S17_enhanced_by_residue_score.csv", index=False)

# ----------------------------------------------------------------------------- F. changes of matched size
print("F. matched size")
Fm = {"KCNQ4": {}, "KCNQ1_matched": {}, "KCNQ1_extended": {}}
rows = []
stack = []
for p in PRED:
    ep, bp, npar = KQ4.within(p, Q4["partial"], Q4["normal"])
    ee, be, _ = KQ4.within(p, Q4["enhanced"], Q4["normal"])
    en, bn, _ = KQ4.within(p, Q4["near_total"], Q4["normal"])
    Fm["KCNQ4"][p] = dict(near_total=pack(en, bn), partial=pack(ep, bp, npar), enhanced=pack(ee, be),
                          partial_minus_enhanced=diff(ep, bp, ee, be))
    stack.append(bp - be)
    rows.append(dict(assay="KCNQ4", score=p, near_total=en, partial=ep, enhanced=ee, difference=ep - ee,
                     d_lo=Fm["KCNQ4"][p]["partial_minus_enhanced"]["lo"], d_hi=Fm["KCNQ4"][p]["partial_minus_enhanced"]["hi"]))
m = np.nanmean(np.vstack(stack), axis=0)
Fm["KCNQ4"]["mean_of_seven"] = dict(est=round(float(np.mean([Fm["KCNQ4"][p]["partial_minus_enhanced"]["est"] for p in PRED])), 4),
                                    lo=round(ci(m)[0], 4), hi=round(ci(m)[1], 4))
Fm["KCNQ4"]["fold_ranges"] = dict(
    enhanced=[round(float(cur[Q4["enhanced"]].min()), 2), round(float(cur[Q4["enhanced"]].max()), 2)],
    partial=[round(float(1 / cur[Q4["partial"]].max()), 2), round(float(1 / cur[Q4["partial"]].min()), 2)])
both = sorted(set(q4.position[Q4["partial"]]) & set(q4.position[Q4["enhanced"]]) & set(q4.position[Q4["normal"]]))
ep6, bp6, _ = KQ4.within("AlphaMissense", Q4["partial"], Q4["normal"], keep=set(both))
ee6, be6, _ = KQ4.within("AlphaMissense", Q4["enhanced"], Q4["normal"], keep=set(both))
Fm["KCNQ4"]["same_residues"] = dict(residues=len(both), partial=round(ep6, 3), enhanced=round(ee6, 3))
stack = []
for p in PRED:
    ep, bp, _ = KQ1M.within(p, Q1M["partial"], Q1M["ref"])
    eh, bh, _ = KQ1M.within(p, Q1M["high"], Q1M["ref"])
    Fm["KCNQ1_matched"][p] = dict(partial=pack(ep, bp), high=pack(eh, bh), partial_minus_high=diff(ep, bp, eh, bh))
    stack.append(bp - bh)
    rows.append(dict(assay="KCNQ1 matched", score=p, near_total=np.nan, partial=ep, enhanced=eh, difference=ep - eh,
                     d_lo=Fm["KCNQ1_matched"][p]["partial_minus_high"]["lo"], d_hi=Fm["KCNQ1_matched"][p]["partial_minus_high"]["hi"]))
m = np.nanmean(np.vstack(stack), axis=0)
Fm["KCNQ1_matched"]["mean_of_seven"] = dict(
    est=round(float(np.mean([Fm["KCNQ1_matched"][p]["partial_minus_high"]["est"] for p in PRED])), 4), lo=round(ci(m)[0], 4), hi=round(ci(m)[1], 4))
for name, a, b in (("partial_vs_high", "partial", "high"), ("strict_partial_vs_strict_high", "strict_partial", "strict_high"),
                   ("loss_vs_strict_high", "loss", "strict_high"), ("strict_low_vs_strict_high", "strict_low", "strict_high")):
    e1, b1, n1 = KQ1X.within("AlphaMissense", Q1X[a], Q1X["ref"])
    e2, b2_, n2 = KQ1X.within("AlphaMissense", Q1X[b], Q1X["ref"])
    Fm["KCNQ1_extended"][name] = dict(low=pack(e1, b1, n1), high=pack(e2, b2_, n2), difference=diff(e1, b1, e2, b2_))
    rows.append(dict(assay="KCNQ1 extended, " + name, score="AlphaMissense", near_total=np.nan, partial=e1, enhanced=e2,
                     difference=e1 - e2, d_lo=Fm["KCNQ1_extended"][name]["difference"]["lo"], d_hi=Fm["KCNQ1_extended"][name]["difference"]["hi"]))
OUT["matched_size"] = Fm
pd.DataFrame(rows).round(4).to_csv(TAB / "Table_S18_matched_size.csv", index=False)

# ----------------------------------------------------------------------------- G. reliability of the high classes
print("G. high classes")
G = {}
SYN_HIGH, SYN_N = 9, 494          # Supplementary Note 4 of the manuscript (synonymous controls above the boundary)
f = KQ1X.d
allq = q1all
hi_all = (allq.q1_assay_class == "high").to_numpy()
not_low = np.isin(allq.q1_assay_class, ["normal", "high"])
motif_all = allq.q1_position.between(659, 665).to_numpy()
strict_all = allq.q1_strict_high.astype(bool).to_numpy()
G["KCNQ1"] = dict(
    high=int(hi_all.sum()), not_low=int(not_low.sum()), synonymous_rate=round(SYN_HIGH / SYN_N, 4),
    expected_at_synonymous_rate=round(SYN_HIGH / SYN_N * not_low.sum(), 0), expected_at_nominal_rate=round(0.025 * not_low.sum(), 0),
    within_one_se=int((hi_all & ((allq.q1_function_score - allq.q1_function_score_sem) <= 1.391)).sum()),
    confident=int(strict_all.sum()),
    motif=dict(high=int((hi_all & motif_all).sum()), scored=int((motif_all & allq.q1_function_score.notna()).sum()),
               reference=int(((allq.q1_assay_class == "normal") & motif_all).sum()), confident=int((strict_all & motif_all).sum())),
    scattered=dict(high=int((hi_all & ~motif_all).sum()), residues=int(allq.position[hi_all & ~motif_all].nunique()),
                   alone_at_residue=int((allq.position[hi_all & ~motif_all].value_counts() == 1).sum()),
                   confident=int((strict_all & ~motif_all).sum())))
split = {}
for name, grp in (("motif", Q1X["high"] & Q1X["motif"]), ("scattered", Q1X["high"] & ~Q1X["motif"]), ("all", Q1X["high"])):
    e, b, n = KQ1X.pooled("AlphaMissense", grp, Q1X["ref"])
    split[name] = pack(e, b, n)
    split[name]["median_score"] = round(float(np.nanmedian(f.AlphaMissense[grp])), 3)
split["reference_median_score"] = round(float(np.nanmedian(f.AlphaMissense[Q1X["ref"]])), 3)
ew, bw, nw = KQ1X.within("AlphaMissense", Q1X["high"] & ~Q1X["motif"], Q1X["ref"])
split["scattered_within"] = pack(ew, bw, nw)
ew, bw, nw = KQ1X.within("AlphaMissense", Q1X["high"], Q1X["ref"])
split["all_within"] = pack(ew, bw, nw)
elig = [p for p, g in f.groupby("position") if (Q1X["high"][g.index]).any() and (Q1X["ref"][g.index]).any()]
split["eligible_residues"] = len(elig)
split["eligible_residues_in_motif"] = sum(659 <= p <= 665 for p in elig)
G["KCNQ1"]["alphamissense_split"] = split
G["KCNQ1"]["matched_panel"] = dict(high=int(Q1M["high"].sum()), high_in_motif=int((Q1M["high"] & Q1M["motif"]).sum()))
m7 = {}
for p in PRED:
    em, bm, nm = KQ1M.pooled(p, Q1M["high"] & Q1M["motif"], Q1M["ref"])
    es, bs, ns = KQ1M.pooled(p, Q1M["high"] & ~Q1M["motif"], Q1M["ref"])
    m7[p] = dict(motif=pack(em, bm, nm), scattered=pack(es, bs, ns))
G["KCNQ1"]["seven_predictors_split"] = m7
nl = h2[~H2["low"]]
sq = np.sqrt(nl.h2_current)
hv = np.sort(h2.h2_current[H2["high"]].to_numpy())
G["KCNH2"] = dict(high=int(H2["high"].sum()), not_low=int(len(nl)), boundary=1.4884,
                  expected_from_control_sd=round(float(len(nl) * (1 - norm.cdf((np.sqrt(1.4884) - 1) / 0.11))), 1),
                  observed_sd_sqrt_current=round(float(sq.std(ddof=1)), 3),
                  expected_from_observed_spread=round(float(len(nl) * (1 - norm.cdf((np.sqrt(1.4884) - sq.mean()) / sq.std(ddof=1)))), 1),
                  high_between_1_50_and_1_70=int(((hv >= 1.495) & (hv <= 1.705)).sum()), highest=round(float(hv.max()), 2),
                  median_high=round(float(np.median(hv)), 2))
gating = {}
for col, name in (("h2_inactivation", "tail_current_ratio"), ("h2_deactivation", "current_remaining_500ms"), ("h2_dv", "shift_half_activation_mV")):
    a, b_ = h2.loc[H2["high"], col].dropna(), h2.loc[H2["ref"], col].dropna()
    gating[name] = dict(high_median=round(float(a.median()), 2), reference_median=round(float(b_.median()), 2),
                        mann_whitney_p=float(f"{mannwhitneyu(a, b_).pvalue:.2e}"))
G["KCNH2"]["gating"] = gating
OUT["high_classes"] = G

# ----------------------------------------------------------------------------- H. counts for Section 3.1
dv, dvs, codv = q4.dv.to_numpy(float), q4.dv_sem.to_numpy(float), q4.co_dv.to_numpy(float)
shift = Q4["right"] | Q4["left"]
OUT["voltage_shift_counts"] = dict(
    shifts=int(shift.sum()), exceed_by_two_se=int((shift & (np.abs(dv) - 2 * dvs >= 10)).sum()),
    rightward_persist=int((Q4["right"] & (codv >= 10)).sum()), leftward_persist=int((Q4["left"] & (codv <= -10)).sum()))

# ----------------------------------------------------------------------------- I. the shuffle: range, power
print("I. shuffle")


def shuffle_study(panel, score, a, b, target=None, draws=4000, seed=SEED + 7):
    """Labels move within residues, scores stay. Returns null ranges for the pooled and the same residue
    statistic, the attainable range of the pooled AUROC, and, if `target` is given, the share of label
    sets with expected same residue AUROC equal to `target` that exceed each upper null limit."""
    rng = np.random.default_rng(seed)
    s = panel.d[score].to_numpy(float)
    use = (a | b) & ~np.isnan(s)
    idx = np.flatnonzero(use)
    s_u, y_u, pos_u = s[idx], a[idx], panel.d.position.to_numpy()[idx]
    grank = rankdata(s_u)
    n1, n0 = int(y_u.sum()), int((~y_u).sum())
    groups = []
    fixed = 0.0
    for p in np.unique(pos_u):
        g = np.flatnonzero(pos_u == p)
        k = int(y_u[g].sum())
        if 0 < k < len(g):
            lr = rankdata(s_u[g])
            groups.append((grank[g], lr, k, len(g)))
        else:
            fixed += grank[g][y_u[g]].sum()
    noise = [rng.gumbel(size=(draws, n)) for _, _, _, n in groups]

    def run(lam):
        pooled_sum = np.full(draws, fixed)
        num = np.zeros(draws)
        den = 0.0
        for (gr, lr, k, n), z in zip(groups, noise):
            keys = lam * (lr - 1) / max(n - 1, 1) + z
            top = np.argpartition(-keys, k - 1, axis=1)[:, :k]
            pooled_sum += gr[top].sum(1)
            wgt = k * (n - k) / (n + 1)
            num += wgt * (lr[top].sum(1) - k * (k + 1) / 2) / (k * (n - k))
            den += wgt
        return (pooled_sum - n1 * (n1 + 1) / 2) / (n1 * n0), num / den

    null_pooled, null_within = run(0.0)
    obs_pooled = auroc(s_u[y_u], s_u[~y_u])
    w, v, _ = panel.parts(score, a, b)
    obs_within = float((w * v).sum() / w.sum())
    best = np.full(1, fixed)
    worst = np.full(1, fixed)
    for gr, lr, k, n in groups:
        order = np.sort(gr)
        best += order[-k:].sum()
        worst += order[:k].sum()
    out = dict(residues_with_both=len(groups), observed_pooled=round(float(obs_pooled), 4), observed_within=round(obs_within, 4),
               pooled_null=[round(float(x), 4) for x in np.percentile(null_pooled, [2.5, 97.5])],
               within_null=[round(float(x), 4) for x in np.percentile(null_within, [2.5, 97.5])],
               within_p_two_sided=round(float((np.abs(null_within - 0.5) >= abs(obs_within - 0.5)).mean()), 4),
               pooled_attainable=[round(float((worst[0] - n1 * (n1 + 1) / 2) / (n1 * n0)), 4),
                                  round(float((best[0] - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)])
    if target is not None:
        lo, hi = 0.0, 40.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if run(mid)[1].mean() < target:
                lo = mid
            else:
                hi = mid
        tp, tw = run((lo + hi) / 2)
        out["power"] = dict(target_within=round(float(target), 4), achieved_within=round(float(tw.mean()), 4),
                            pooled_statistic=round(float((tp > np.percentile(null_pooled, 97.5)).mean()), 3),
                            within_statistic=round(float((tw > np.percentile(null_within, 97.5)).mean()), 3))
    return out


S = {}
rows = []
for p in PRED:
    red = shuffle_study(KQ4, p, Q4["reduced"], Q4["normal"], draws=2000)
    enh = shuffle_study(KQ4, p, Q4["enhanced"], Q4["normal"], target=red["observed_within"], draws=20000)
    S[p] = dict(reduced=red, enhanced=enh)
    rows.append(dict(score=p, class_="enhanced", **{k: v for k, v in enh.items() if k != "power"}, **enh["power"]))
    rows.append(dict(score=p, class_="reduced", **red))
OUT["shuffle"] = S
pd.DataFrame(rows).to_csv(TAB / "Table_S19_shuffle_power.csv", index=False)

(RES / "channels.json").write_text(json.dumps(OUT, indent=1))
print("written", RES / "channels.json")
