"""Residue matched benchmarking of variant effect scores.

A pooled benchmark compares every altered substitution with every reference
substitution in a protein. Nearly all of those pairs compare two different
residues, so the pooled statistic rewards a score for knowing which residues
matter and says little about whether it can tell one replacement from another
at the same residue. The statistics here separate the two.

All scores are oriented so that a higher score means a larger predicted effect.
AUROC is the probability that an altered substitution scores above a reference
substitution, with ties counted as one half.

    across the protein   every altered against every reference substitution
    altered fixed        altered substitutions at eligible residues against
                         every reference substitution
    eligible positions   altered against reference, both at eligible residues
    within residues      AUROC inside each eligible residue, combined with
                         van Elteren weights ab / (a + b + 1)
    expected             exact expectation of the first statistic when labels
                         are shuffled inside residues, so that only the
                         position of a substitution carries signal

A residue is eligible when it has at least one altered and one reference
substitution with a score. Intervals come from a bootstrap over residues:
residues are drawn with replacement and every substitution at a drawn residue
enters with its multiplicity. Eligibility is fixed on the observed data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata

__all__ = ["auroc", "weighted_auroc", "Estimate", "ResiduePanel"]


def auroc(first, second) -> float:
    """Probability that a value of `first` exceeds a value of `second`; ties count one half."""
    first = np.asarray(first, float)
    second = np.asarray(second, float)
    if len(first) == 0 or len(second) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([first, second]))
    a, b = len(first), len(second)
    return float((ranks[:a].sum() - a * (a + 1) / 2) / (a * b))


def weighted_auroc(score, w_first, w_second) -> float:
    """sum_ij w_first[i] w_second[j] K(score[i], score[j]) / (sum w_first * sum w_second).

    K is 1 when the first score is higher, one half when the two are equal and 0 otherwise.
    Every pair of indices counts, including a substitution paired with itself.
    """
    score = np.asarray(score, float)
    w_first = np.asarray(w_first, float)
    w_second = np.asarray(w_second, float)
    values, inverse = np.unique(score, return_inverse=True)
    mass = np.bincount(inverse, weights=w_second, minlength=len(values))
    below = np.cumsum(mass) - mass
    total = w_first.sum() * w_second.sum()
    if total == 0:
        return float("nan")
    return float((w_first * (below[inverse] + 0.5 * mass[inverse])).sum() / total)


@dataclass
class Estimate:
    """A statistic with its percentile interval and the bootstrap draws behind it."""

    estimate: float
    lower: float
    upper: float
    counts: dict = field(default_factory=dict)
    draws: np.ndarray = field(default=None, repr=False, compare=False)

    def minus(self, other: "Estimate", level: float = 0.95) -> "Estimate":
        """Paired difference. Both estimates must come from the same panel."""
        d = self.draws - other.draws
        lo, hi = _interval(d, level)
        return Estimate(self.estimate - other.estimate, lo, hi, {}, d)

    def as_dict(self) -> dict:
        out = {"estimate": self.estimate, "lower": self.lower, "upper": self.upper}
        out.update(self.counts)
        return out


def _product(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """matrix @ vector, with a test of the result in place of floating point warnings.

    Some BLAS builds (Apple Accelerate in the numpy wheels for macOS) set the divide, overflow and
    invalid flags in this product although every operand is finite, and numpy reports each flag as a
    RuntimeWarning. The flags are ignored here and the result is tested instead.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out = matrix @ vector
    if np.isfinite(vector).all() and not np.isfinite(out).all():
        raise FloatingPointError("the product of the bootstrap weights and the residue terms is not finite")
    return out


def _interval(draws: np.ndarray, level: float):
    if draws is None or np.all(np.isnan(draws)):
        return float("nan"), float("nan")
    tail = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(draws, [tail, 100 - tail])
    return float(lo), float(hi)


class ResiduePanel:
    """Residue positions of the substitutions of one assay, with a residue bootstrap.

    positions      residue number of every substitution, in table order
    draws          number of bootstrap samples of residues
    seed           seed of the bootstrap
    all_positions  residues to resample from. The default is the residues that occur in
                   `positions`. Pass every residue of the protein to resample those too.
    """

    def __init__(self, positions, *, draws: int = 5000, seed: int = 0, all_positions=None,
                 level: float = 0.95, chunk: int = 250):
        positions = np.asarray(positions)
        universe = np.unique(positions) if all_positions is None else np.unique(np.asarray(all_positions))
        if not np.isin(positions, universe).all():
            raise ValueError("all_positions must contain every residue in positions")
        self.residues = universe
        self.code = np.searchsorted(universe, positions)
        self.n = len(positions)
        self.level = level
        self.chunk = chunk
        rng = np.random.default_rng(seed)
        k = len(universe)
        self.M = rng.multinomial(k, np.full(k, 1.0 / k), size=draws).astype(np.float64)

    # ------------------------------------------------------------------ helpers
    def _inputs(self, score, altered, reference):
        score = np.asarray(score, float)
        altered = np.asarray(altered, bool)
        reference = np.asarray(reference, bool)
        if not (len(score) == len(altered) == len(reference) == self.n):
            raise ValueError("score and class masks must have one entry per substitution")
        if (altered & reference).any():
            raise ValueError("a substitution cannot be both altered and reference")
        scored = ~np.isnan(score)
        return score, altered & scored, reference & scored

    def _counts(self, a, b):
        k = len(self.residues)
        ar = np.bincount(self.code, weights=a, minlength=k)
        br = np.bincount(self.code, weights=b, minlength=k)
        return ar, br

    def eligible(self, score, altered, reference) -> np.ndarray:
        """True for scored substitutions at residues with both classes."""
        score, a, b = self._inputs(score, altered, reference)
        ar, br = self._counts(a, b)
        return ((ar > 0) & (br > 0))[self.code] & (a | b)

    def _pooled_draws(self, score, wa, wb) -> np.ndarray:
        use = (wa > 0) | (wb > 0)
        s, code = score[use], self.code[use]
        order = np.argsort(s, kind="stable")
        s, code, wa, wb = s[order], code[order], wa[use][order], wb[use][order]
        starts = np.concatenate([[0], np.flatnonzero(s[1:] != s[:-1]) + 1])
        out = np.empty(len(self.M))
        for lo in range(0, len(self.M), self.chunk):
            w = self.M[lo:lo + self.chunk][:, code]
            ag = np.add.reduceat(w * wa, starts, axis=1)
            bg = np.add.reduceat(w * wb, starts, axis=1)
            below = np.cumsum(bg, axis=1) - bg
            num = (ag * (below + 0.5 * bg)).sum(axis=1)
            den = ag.sum(axis=1) * bg.sum(axis=1)
            out[lo:lo + self.chunk] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        return out

    def _pooled(self, score, a, b) -> Estimate:
        est = auroc(score[a], score[b])
        draws = self._pooled_draws(score, a.astype(float), b.astype(float))
        lo, hi = _interval(draws, self.level)
        return Estimate(est, lo, hi, {"n_altered": int(a.sum()), "n_reference": int(b.sum())}, draws)

    # --------------------------------------------------------------- statistics
    def across(self, score, altered, reference) -> Estimate:
        """Every altered against every reference substitution in the protein."""
        score, a, b = self._inputs(score, altered, reference)
        return self._pooled(score, a, b)

    def within(self, score, altered, reference) -> Estimate:
        """AUROC inside each eligible residue, combined with weights ab / (a + b + 1)."""
        score, a, b = self._inputs(score, altered, reference)
        k = len(self.residues)
        num = np.zeros(k)
        den = np.zeros(k)
        pairs = 0
        order = np.argsort(self.code, kind="stable")
        bounds = np.searchsorted(self.code[order], np.arange(k + 1))
        for r in range(k):
            members = order[bounds[r]:bounds[r + 1]]
            x, y = score[members[a[members]]], score[members[b[members]]]
            if len(x) and len(y):
                w = len(x) * len(y) / (len(x) + len(y) + 1.0)
                num[r] = w * auroc(x, y)
                den[r] = w
                pairs += len(x) * len(y)
        used = den > 0
        counts = {"residues": int(used.sum()), "pairs": int(pairs),
                  "n_altered": int((a & used[self.code]).sum()), "n_reference": int((b & used[self.code]).sum())}
        if not used.any():
            return Estimate(float("nan"), float("nan"), float("nan"), counts, np.full(len(self.M), np.nan))
        d = _product(self.M, den)
        draws = np.where(d > 0, _product(self.M, num) / np.where(d > 0, d, 1.0), np.nan)
        lo, hi = _interval(draws, self.level)
        return Estimate(float(num.sum() / den.sum()), lo, hi, counts, draws)

    def expected(self, score, altered, reference) -> Estimate:
        """Exact expectation of the pooled AUROC when labels are shuffled inside residues.

        Each residue keeps its number of altered substitutions and each substitution keeps
        its score, so the result is what the positions of the two classes alone would give.
        """
        score, a, b = self._inputs(score, altered, reference)
        ar, br = self._counts(a, b)
        nr = ar + br
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(nr > 0, ar / np.where(nr > 0, nr, 1), 0.0)[self.code] * (a | b)
            q = np.where(nr > 0, br / np.where(nr > 0, nr, 1), 0.0)[self.code] * (a | b)
        use = a | b
        est = weighted_auroc(score[use], p[use], q[use])
        draws = self._pooled_draws(score, p, q)
        lo, hi = _interval(draws, self.level)
        return Estimate(est, lo, hi, {}, draws)

    def ladder(self, score, altered, reference) -> dict:
        """The four control choices, the position only expectation and their paired differences."""
        score, a, b = self._inputs(score, altered, reference)
        elig = self.eligible(score, a, b)
        out = {
            "across": self._pooled(score, a, b),
            "altered_fixed": self._pooled(score, a & elig, b),
            "eligible": self._pooled(score, a & elig, b & elig),
            "within": self.within(score, a, b),
            "expected": self.expected(score, a, b),
        }
        out["control_swap"] = out["eligible"].minus(out["altered_fixed"], self.level)
        out["within_minus_across"] = out["within"].minus(out["across"], self.level)
        out["across_minus_expected"] = out["across"].minus(out["expected"], self.level)
        return out

    def shuffle(self, score, altered, reference, *, draws: int = 50000, seed: int = 0, chunk: int = 2000) -> dict:
        """Monte Carlo distribution of the pooled and within residue AUROC under shuffled labels.

        Labels move only among the scored substitutions of the same residue. The returned
        ranges are the central 95% of the shuffled values. The two sided p value counts
        shuffles at least as far from the null mean as the observed value.
        """
        score, a, b = self._inputs(score, altered, reference)
        use = a | b
        s, code, alt = score[use], self.code[use], a[use]
        n_a, n_b = int(alt.sum()), int((~alt).sum())
        k = len(self.residues)
        ar = np.bincount(code, weights=alt, minlength=k)
        nr = np.bincount(code, minlength=k).astype(float)
        br = nr - ar
        elig = ((ar > 0) & (br > 0))[code]
        ranks = rankdata(s)
        within_rank = np.empty(len(s))
        order = np.argsort(code, kind="stable")
        bounds = np.searchsorted(code[order], np.arange(k + 1))
        for r in np.flatnonzero(nr > 0):
            members = order[bounds[r]:bounds[r + 1]]
            within_rank[members] = rankdata(s[members])
        weight = ar * br / (nr + 1.0)
        w_total = weight[(ar > 0) & (br > 0)].sum()
        offset = (ar * (ar + 1) / (2 * (nr + 1.0)))[(ar > 0) & (br > 0)].sum()

        def pooled_stat(rank_sum):
            return (rank_sum - n_a * (n_a + 1) / 2) / (n_a * n_b)

        def within_stat(value_sum):
            return (value_sum - offset) / w_total

        e_idx = np.flatnonzero(elig)
        e_idx = e_idx[np.argsort(code[e_idx], kind="stable")]
        e_code = code[e_idx]
        start = np.searchsorted(e_code, e_code)
        slot_is_altered = (np.arange(len(e_idx)) - start) < ar[e_code]
        fixed = ranks[alt & ~elig].sum()
        e_rank = ranks[e_idx]
        e_value = within_rank[e_idx] / (nr[e_code] + 1.0)
        observed_pooled = pooled_stat(ranks[alt].sum())
        observed_within = within_stat((within_rank[alt & elig] / (nr[code[alt & elig]] + 1.0)).sum()) if w_total > 0 else float("nan")

        rng = np.random.default_rng(seed)
        null_pooled = np.empty(draws)
        null_within = np.empty(draws)
        for lo in range(0, draws, chunk):
            c = min(chunk, draws - lo)
            perm = np.argsort(e_code + rng.random((c, len(e_idx))), axis=1)[:, slot_is_altered]
            null_pooled[lo:lo + c] = pooled_stat(e_rank[perm].sum(axis=1) + fixed)
            null_within[lo:lo + c] = within_stat(e_value[perm].sum(axis=1)) if w_total > 0 else np.nan

        def describe(observed, null):
            centre = null.mean()
            extreme = np.abs(null - centre) >= abs(observed - centre) - 1e-12
            return {"observed": float(observed), "null_mean": float(centre),
                    "lower": float(np.percentile(null, 2.5)), "upper": float(np.percentile(null, 97.5)),
                    "p_two_sided": float((extreme.sum() + 1) / (len(null) + 1))}

        out = {"pooled": describe(observed_pooled, null_pooled), "within": describe(observed_within, null_within),
               "residues_where_labels_move": int(((ar > 0) & (br > 0)).sum()), "draws": int(draws)}
        return out

    def concordance(self, score, value, *, lower=-np.inf, upper=np.inf, direction: int = 1,
                    gap=(0.0, np.inf)) -> Estimate:
        """Ranking of same residue pairs by a continuous measurement, with no class boundary.

        Pairs need both measurements in (lower, upper] and a measured difference in
        (gap[0], gap[1]]. With direction=+1 the member with the larger measurement is the one
        expected to score higher; with direction=-1 the member with the smaller measurement.
        The estimate is the share of pairs ranked as expected, with tied scores counted half.
        """
        score = np.asarray(score, float)
        value = np.asarray(value, float)
        use = ~np.isnan(score) & ~np.isnan(value) & (value > lower) & (value <= upper)
        k = len(self.residues)
        num = np.zeros(k)
        den = np.zeros(k)
        order = np.argsort(self.code, kind="stable")
        bounds = np.searchsorted(self.code[order], np.arange(k + 1))
        for r in range(k):
            members = order[bounds[r]:bounds[r + 1]]
            members = members[use[members]]
            if len(members) < 2:
                continue
            i, j = np.triu_indices(len(members), 1)
            dv = direction * (value[members][i] - value[members][j])
            ds = score[members][i] - score[members][j]
            keep = (np.abs(dv) > gap[0]) & (np.abs(dv) <= gap[1])
            if keep.any():
                agree = np.where(ds[keep] == 0, 0.5, (np.sign(ds[keep]) == np.sign(dv[keep])).astype(float))
                num[r], den[r] = agree.sum(), keep.sum()
        counts = {"residues": int((den > 0).sum()), "pairs": int(den.sum())}
        if den.sum() == 0:
            return Estimate(float("nan"), float("nan"), float("nan"), counts, np.full(len(self.M), np.nan))
        d = _product(self.M, den)
        draws = np.where(d > 0, _product(self.M, num) / np.where(d > 0, d, 1.0), np.nan)
        lo, hi = _interval(draws, self.level)
        return Estimate(float(num.sum() / den.sum()), lo, hi, counts, draws)
