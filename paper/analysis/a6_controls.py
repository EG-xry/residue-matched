"""KCNQ4 controls for ascertainment, magnitude and LoGoFunc interpretation.

Run after a1. Each exploratory contrast is based on fixed observed classes.
Use the *same* sample of residue counts for every estimate in a paired
difference. The tables report unadjusted, pointwise percentile intervals.
No external data or changes to the primary analyses
are required. Run test_a6_controls.py for independent numerical checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from a2_kcnq4_tests import PREDICTORS

ROOT = Path(__file__).resolve().parents[1]
SEED = 9132
N_BOOT = 5000
# Lock the candidate regions to those described in the primary analysis.
REGIONS = [(72, 93), (156, 161), (556, 584)]


@dataclass
class Estimate:
    point: float
    draws: np.ndarray
    counts: dict

    def minus(self, other, *, same_pairs=False):
        """Retain eligibility counts only if both scores use identical pairs."""
        if same_pairs and self.counts != other.counts:
            raise ValueError("Inconsistent counts in a paired score comparison")
        counts = self.counts if same_pairs else {key: None for key in self.counts}
        return Estimate(self.point - other.point, self.draws - other.draws, counts)

    def record(self):
        valid = self.draws[np.isfinite(self.draws)]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return dict(estimate=float(self.point), lo=float(lo), hi=float(hi),
                    **self.counts, n_boot=int(len(valid)))


class Residues:
    """One bootstrap of positions. Eligibility is determined before resampling."""

    def __init__(self, positions, n=N_BOOT, seed=SEED):
        self.sites, self.code = np.unique(positions, return_inverse=True)
        k = len(self.sites)
        rng = np.random.default_rng(seed)
        self.mult = rng.multinomial(k, np.full(k, 1/k), size=n).astype(np.int32)

    def counts(self, i, j, n_pairs=None, within_pairs=None):
        a, b = self.code[i], self.code[j]
        if within_pairs is None:
            within_pairs = np.bincount(a, minlength=len(self.sites)) @ np.bincount(b, minlength=len(self.sites))
        return dict(n_pos=len(i), n_neg=len(j), n_sites=len(np.union1d(a, b)),
                    n_pairs=int(len(i)*len(j) if n_pairs is None else n_pairs),
                    n_within_site_pairs=int(within_pairs))

    def eligible(self, mask_a, mask_b):
        shared = np.intersect1d(self.code[mask_a], self.code[mask_b])
        return np.isin(self.code, shared)

    def pooled(self, score, mask_a, mask_b):
        """Tie-corrected AUROC for all scored pairs using weighted rank sums."""
        ok = np.isfinite(score)
        i = np.flatnonzero(mask_a & ok)
        j = np.flatnonzero(mask_b & ok)
        if not (len(i) and len(j)):
            raise ValueError("Empty class")
        j = j[np.argsort(score[j])]
        # For each positive, sum negative weights below its score and add
        # half the weight tied with it. This equals the midpoint of the CDFs.
        l = np.searchsorted(score[j], score[i], side="left")
        r = np.searchsorted(score[j], score[i], side="right")
        point = (l+r).mean() / (2*len(j))
        draws = np.empty(len(self.mult))
        step = 256
        for first in range(0, len(draws), step):
            weights = self.mult[first:first+step]
            pos = weights[:, self.code[i]]
            cum = np.zeros((len(weights), len(j)+1), np.int32)
            np.cumsum(weights[:, self.code[j]], axis=1, out=cum[:, 1:])
            numerator = (pos*(cum[:, l]+cum[:, r])).sum(axis=1)
            denominator = 2*pos.sum(axis=1)*cum[:, -1]
            with np.errstate(invalid="ignore"):
                draws[first:first+step] = numerator / denominator
        return Estimate(point, draws, self.counts(i, j))

    def within(self, score, mask_a, mask_b, *, equal=False):
        """AUROCs conditional on site, using van Elteren or equal site weights."""
        ok = np.isfinite(score)
        both = self.eligible(mask_a & ok, mask_b & ok)
        i = np.flatnonzero(mask_a & ok & both)
        j = np.flatnonzero(mask_b & ok & both)
        sites = np.unique(self.code[i])
        if len(sites) == 0:
            raise ValueError("No site with both classes")
        values, weights = [], []
        for site in sites:
            a = score[i[self.code[i] == site]][:, None]
            b = score[j[self.code[j] == site]]
            values.append(((a > b) + .5*(a == b)).mean())
            weights.append(1. if equal else len(a)*len(b)/(len(a)+len(b)+1))
        w = self.mult[:, sites] * weights
        with np.errstate(invalid="ignore"):
            draws = (w*values).sum(axis=1) / w.sum(axis=1)
        counts = self.counts(i, j)
        counts["n_pairs"] = counts["n_within_site_pairs"]
        return Estimate(np.average(values, weights=weights), draws, counts)

    def matched(self, score, i, j):
        """One vote per qualifying pair, including repeated uses of a variant.

        Pairs within a site move as one cluster, and pairs spanning two sites
        have the product of those site multiplicities. No independence of the
        pairs is assumed. This is a conditional concordance, not a pooled ROC.
        """
        ok = np.isfinite(score[i]) & np.isfinite(score[j])
        i, j = i[ok], j[ok]
        win = (score[i] > score[j]) + .5*(score[i] == score[j])
        a, b = self.code[i], self.code[j]
        draws = np.empty(len(self.mult))
        for start in range(0, len(draws), 256):
            m = self.mult[start:start+256]
            w = m[:, a]*np.where(a == b, 1, m[:, b])
            with np.errstate(invalid="ignore"):
                draws[start:start+256] = (w*win).sum(axis=1) / w.sum(axis=1)
        return Estimate(win.mean(), draws, self.counts(
            np.unique(i), np.unique(j), len(i), int(np.sum(a == b))))


def analyse(t):
    t = t.sort_values(["position", "variant"]).reset_index(drop=True).copy()
    assert len(t) == t.variant.nunique() == 4085 and t.position.nunique() == 695
    t["esm1b_neg_llr"] = -t.esm1b_llr
    t["logofunc_path"] = 1 - t.logofunc_neutral
    p = t[["logofunc_gof", "logofunc_lof", "logofunc_neutral"]].to_numpy()
    present = np.isfinite(p).all(axis=1)
    assert np.all(np.isfinite(p).any(axis=1) == present)
    assert np.allclose(p[present].sum(axis=1), 1, atol=1e-12, rtol=0)
    assert np.all((p[present] >= 0) & (p[present] <= 1))
    assert np.all(p[present, 0] + p[present, 1] > 0)
    gof, lof, neutral = p.T
    direction = dict(margin=gof-lof, neutral=neutral, conditional=gof/(gof+lof), gof=gof)
    scores = {name: t[col].to_numpy() for name, col in PREDICTORS.items()}
    current = t.current.to_numpy()
    sem = t.current_sem.to_numpy()
    dv = t.dv.to_numpy()
    co = t.co_current.to_numpy()
    co_dv = t.co_dv.to_numpy()
    cls = t.assay_class.to_numpy()
    enhanced = cls == "current_enhanced"
    reduced = cls == "current_reduced"
    normal = cls == "normal"
    partial = reduced & (current >= .25)
    pos = t.position.to_numpy()
    boot = Residues(pos)
    assert np.isfinite(co[reduced]).all()
    impaired, rescued = reduced & (co <= .77), reduced & (co > .77)
    assert np.isfinite(co_dv[rescued]).all()
    clash = rescued & (np.abs(co_dv) >= 10)
    out = {"seed": SEED, "n_boot": N_BOOT, "n_sites": len(boot.sites),
           "n_scored_logofunc": int(present.sum()),
           "rescue": dict(impaired=int(impaired.sum()), above_threshold=int(rescued.sum()),
                          shifted=int(clash.sum()), left=int((clash & (co_dv <= -10)).sum()),
                          right=int((clash & (co_dv >= 10)).sum()))}
    rows = []

    def save(analysis, contrast, score, result, note, estimand="AUROC"):
        leaf = result.record()
        tab = out.setdefault(analysis, {}).setdefault(contrast, {})
        if score in tab:
            raise ValueError((analysis, contrast, score))
        tab[score] = leaf
        rows.append(dict(control_analysis=analysis, control_contrast=contrast,
                         control_score=score, estimand=estimand, **leaf, control_note=note))

    # Compare direction rankings on exactly the same observations. A good
    # neutral score can rank small changes above severe losses on its own.
    def save_direction(analysis, contrast, estimates, note, unit="AUROC"):
        for name, res in estimates.items():
            save(analysis, contrast, name, res, note, unit)
        for name in ["margin", "conditional"]:
            d = estimates[name].minus(estimates["neutral"], same_pairs=True)
            save(analysis, contrast, name+"_minus_neutral", d, note, unit+" difference")

    for contrast, a, b in [
        ("enhanced_vs_reduced", enhanced, reduced),
        ("enhanced_vs_partial", enhanced, partial),
        ("left_vs_right", cls == "gating_left", cls == "gating_right")
    ]:
        for label, fn, note in [
            ("direction_pooled", boot.pooled, "All scored pairs"),
            ("direction_within", boot.within, "Same residue only, van Elteren weights")
        ]:
            save_direction(label, contrast, {k: fn(x, a, b) for k, x in direction.items()}, note)

    # Fold magnitude is always positive on the partial and enhanced subsets.
    # Each pair is retained when max(m1,m2)/min(m1,m2) <= the given factor,
    # where m1 = current relative to WT and m2 = reciprocal of that ratio.
    i, j = np.flatnonzero(enhanced), np.flatnonzero(partial)
    gap = np.abs(np.log(current[i, None]) + np.log(current[j]))
    for factor in [1.10, 1.20]:
        ai, bj = np.nonzero(gap <= np.log(factor))
        u, v = i[ai], j[bj]
        label = f"fold_ratio_{factor:.2f}"
        contrast = "enhanced_vs_partial"
        note = f"Larger fold magnitude at most {factor:.2f} times the smaller. Equal weight per pair."
        for name, x in scores.items():
            save(label, contrast, name, boot.matched(x, u, v), note, "concordance")
        save_direction(label, contrast, {k: boot.matched(x, u, v) for k, x in direction.items()},
                       note, "concordance")

    # Counts at each eligibility step are score specific. Common sites below
    # require all three classes and use identical weights for both contrasts.
    for name, x in scores.items():
        ok = np.isfinite(x)
        shared = boot.eligible(enhanced & ok, normal & ok) & boot.eligible(reduced & ok, normal & ok)
        site_mean = pd.Series(x).groupby(pos).transform("mean").to_numpy()
        site_mean[~ok] = np.nan
        matched = {}
        for contrast, a in [("enhanced_vs_normal", enhanced), ("reduced_vs_normal", reduced)]:
            eligible = boot.eligible(a & ok, normal & ok)
            full = boot.pooled(x, a, normal)
            eligible_cases = boot.pooled(x, a & eligible, normal)
            eligible_pool = boot.pooled(x, a & eligible, normal & eligible)
            same_site = boot.within(x, a, normal)
            fixed = boot.pooled(site_mean, a, normal)
            common = boot.within(x, a & shared, normal & shared, equal=True)
            matched[contrast] = {"all":full, "eligible_pool":eligible_pool, "same_site":same_site, "common_sites":common}
            for step, res, note in [
                ("all", full, "All scored variants"),
                ("eligible_cases", eligible_cases, "Cases with a normal neighbour, all controls"),
                ("eligible_pool", eligible_pool, "Both classes from eligible residues, cross-site pairs allowed"),
                ("same_site", same_site, "Eligible pool restricted to same-residue pairs, van Elteren weights"),
                ("common_sites", common, "Equal weight per site with enhanced, reduced and normal scores"),
                ("fixed_mean", fixed, "Mean over all scored substitutions at the site, including the focal score")
            ]:
                save(step, contrast, name, res, note)
            for step, diff, note in [
                ("own_minus_fixed", full.minus(fixed, same_pairs=True), "All scored pairs. Own score minus fixed site mean"),
                ("eligible_minus_all", eligible_pool.minus(full), "Eligible pool minus all. See corresponding rows for counts"),
                ("within_minus_eligible", same_site.minus(eligible_pool), "Same site minus eligible pool. Pairing and weights differ")
            ]:
                save(step, contrast, name, diff, note, "AUROC difference")
        for step in ("all", "eligible_pool", "same_site", "common_sites"):
            save(step, "reduced_minus_enhanced", name,
                 matched["reduced_vs_normal"][step].minus(matched["enhanced_vs_normal"][step]),
                 "Paired AUROC difference. See the two detection rows for weights, restrictions and counts",
                 "AUROC difference")

        # Perturb only the cases in the within-site detection analyses.
        for label, contrast, a, note in [
            ("two_sem", "enhanced_vs_normal", enhanced & (current-2*sem > 2.08),
             "Enhanced current minus two SEM exceeds 2.08. Original normal controls"),
            ("two_sem", "reduced_vs_normal", reduced & (current+2*sem < .54),
             "Reduced current plus two SEM below 0.54. Original normal controls"),
            ("exclude_opposing", "enhanced_vs_normal", enhanced & ~(dv >= 10),
             "Exclude enhancement with a rightward shift of at least 10 mV"),
            ("exclude_opposing", "partial_vs_normal", partial & ~(dv <= -10),
             "Exclude partial loss with a leftward shift of at least 10 mV")
        ]:
            save(label, contrast, name, boot.within(x, a, normal), note+". Same residue, van Elteren weights")
        for start, end in REGIONS:
            keep = (pos < start) | (pos > end)
            save(f"omit_{start}_{end}", "enhanced_vs_normal", name,
                 boot.within(x, enhanced & keep, normal & keep),
                 f"Omit residues {start} to {end} inclusive. Same residue, van Elteren weights")
        save("rescue_all", "impaired_vs_above_cutoff", name,
             boot.pooled(x, impaired, rescued), "Coexpression current at or below 0.77 vs above it")
        save("rescue_no_shift", "impaired_vs_above_cutoff", name,
             boot.pooled(x, impaired, rescued & ~clash),
             "Omit shifts of at least 10 mV from the above-cutoff group. Keep impaired variants unchanged")

    out["eligibility"] = {
        "enhanced_two_sem": int((enhanced & (current-2*sem > 2.08)).sum()),
        "reduced_two_sem": int((reduced & (current+2*sem < .54)).sum()),
        "all_three_sites": sorted(map(int, np.unique(pos[boot.eligible(enhanced, reduced) & boot.eligible(enhanced, normal)]))),
        "partial_three_sites": sorted(map(int, np.unique(pos[boot.eligible(enhanced, partial) & boot.eligible(enhanced, normal)]))),
        "opposing_enhanced": int((enhanced & (dv >= 10)).sum()),
        "opposing_partial": int((partial & (dv <= -10)).sum())
    }
    table = pd.DataFrame(rows)
    for key in ["n_pos", "n_neg", "n_sites", "n_pairs", "n_within_site_pairs"]:
        table[key] = table[key].astype("Int64")
    return out, table


def main():
    out, table = analyse(pd.read_csv(ROOT / "data/kcnq4_assay_table.csv"))
    (ROOT / "results/controls.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    table.to_csv(ROOT / "supplement/Table_S8_controls.csv", index=False)
    print(f"Table S8: {len(table)} rows. Valid draws per row: {table.n_boot.min()} to {table.n_boot.max()}")
    print(out["eligibility"])


if __name__ == "__main__":
    main()
