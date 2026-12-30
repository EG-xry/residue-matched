"""Tests for a6. Run after a1 and a6, or use Python's unittest discovery."""

import json
import unittest

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from a6_controls import ROOT, Residues, PREDICTORS, N_BOOT


def brute_win(x, i, j):
    return float(x[i] > x[j]) + .5*float(x[i] == x[j])


class BootstrapTests(unittest.TestCase):
    """Check zero-weight draws, ties, missing values and shared positions."""

    def setUp(self):
        self.x = np.array([.3, .3, .8, .2, .7, np.nan, .8, .6])
        self.site = np.array([1, 1, 1, 2, 2, 2, 3, 4])
        self.res = Residues(self.site, n=40)
        self.a = np.array([True, False, False, True, False, True, True, False])
        self.b = ~self.a
        self.pairs = [(i, j) for i in np.flatnonzero(self.a) for j in np.flatnonzero(self.b)
                      if np.isfinite(self.x[i]) and np.isfinite(self.x[j])]
        self.mult = np.vstack([np.ones(4), self.res.mult])

    def test_pooled(self):
        got = self.res.pooled(self.x, self.a, self.b)
        expected = []
        for m in self.mult:
            wins = [brute_win(self.x, i, j) for i, j in self.pairs
                    for _ in range(int(m[self.site[i]-1]*m[self.site[j]-1]))]
            expected.append(np.mean(wins) if wins else np.nan)
        np.testing.assert_allclose([got.point, *got.draws], expected, equal_nan=True)
        self.assertEqual(got.counts["n_pairs"], 12)
        self.assertEqual(got.counts["n_within_site_pairs"], 3)

    def test_within_weights(self):
        for equal in [True, False]:
            got = self.res.within(self.x, self.a, self.b, equal=equal)
            # Position one has 2 pairs with a tie and a loss (AUROC .25).
            # Position two has one pair (a loss). Other sites have no match.
            wa, wb = (1, 1) if equal else (2/4, 1/3)
            a, b = self.mult[:, 0]*wa, self.mult[:, 1]*wb
            with np.errstate(invalid="ignore"):
                expected = .25*a/(a+b)
            np.testing.assert_allclose([got.point, *got.draws], expected, equal_nan=True)
            self.assertEqual(got.counts["n_pairs"], 3)
            self.assertEqual(got.counts["n_sites"], 2)
            self.assertEqual(got.record()["n_boot"], np.isfinite(expected[1:]).sum())

    def test_matched_and_paired(self):
        # The first pair is one linked cluster. The other pair spans positions.
        i, j = np.array([0, 6, 5]), np.array([1, 7, 4])
        got = self.res.matched(self.x, i, j)
        rev = self.res.matched(-self.x, i, j)
        n, _, k, l = self.mult.T
        with np.errstate(invalid="ignore"):
            expected = (.5*n + k*l)/(n+k*l)
        np.testing.assert_allclose([got.point, *got.draws], expected, equal_nan=True)
        d = got.minus(rev, same_pairs=True)
        np.testing.assert_allclose([d.point, *d.draws], 2*expected-1, atol=1e-14, equal_nan=True)
        self.assertEqual(got.counts["n_pairs"], 2)


class AssayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = pd.read_csv(ROOT / "data/kcnq4_assay_table.csv")
        cls.t["esm1b_neg_llr"] = -cls.t.esm1b_llr
        cls.t["logofunc_path"] = 1 - cls.t.logofunc_neutral
        cls.out = json.loads((ROOT / "results/controls.json").read_text())
        cls.table = pd.read_csv(ROOT / "supplement/Table_S8_controls.csv")

    def test_global_and_within(self):
        for name, col in PREDICTORS.items():
            d = self.t.dropna(subset=[col])
            n = d.assay_class.eq("normal")
            for a in ["enhanced", "reduced"]:
                p = d.assay_class.eq("current_"+a)
                ctr = a+"_vs_normal"
                full = mannwhitneyu(d.loc[p, col], d.loc[n, col]).statistic/(p.sum()*n.sum())
                self.assertAlmostEqual(self.out["all"][ctr][name]["estimate"], full)
                # Enumerate admissible pairs and compute raw wins independently.
                cases = d.loc[p, ["position", col]]
                controls = d.loc[n, ["position", col]]
                pairs = cases.merge(controls, on="position")
                wins = ((pairs[col+"_x"] > pairs[col+"_y"])
                        + .5*(pairs[col+"_x"] == pairs[col+"_y"]))
                sizes = pd.concat([cases, controls]).groupby("position").size()
                expected = np.average(wins, weights=1/(pairs.position.map(sizes)+1))
                got = self.out["same_site"][ctr][name]
                self.assertAlmostEqual(got["estimate"], expected)
                self.assertEqual(got["n_pairs"], len(pairs))

    def test_neutral_inverse_and_counts(self):
        d = self.t.dropna(subset=["logofunc_neutral"])
        a, b = d.assay_class.eq("current_enhanced"), d.assay_class.eq("current_reduced")
        u = mannwhitneyu(d.loc[a, "logofunc_path"], d.loc[b, "logofunc_path"]).statistic
        z = self.out["direction_pooled"]["enhanced_vs_reduced"]
        self.assertAlmostEqual(z["neutral"]["estimate"], 1-u/(a.sum()*b.sum()))
        self.assertAlmostEqual(z["margin_minus_neutral"]["estimate"],
                               z["margin"]["estimate"]-z["neutral"]["estimate"])
        self.assertEqual(self.out["direction_within"]["enhanced_vs_partial"]["neutral"]["n_sites"], 7)
        self.assertEqual(len(self.out["eligibility"]["all_three_sites"]), 15)
        self.assertEqual(self.out["rescue"]["shifted"], 27)

    def test_raw_logofunc(self):
        # Reconstruct canonical protein changes from dbNSFP amino acid fields
        # independently of a1, which parses the VEP protein HGVS annotation.
        labels = ["neutral", "gof", "lof"]
        keys = ["chr", "pos", "ref", "alt"]
        raw = pd.read_csv(ROOT/"data/kcnq4_logofunc_region.tsv", sep="\t", header=None,
                          names=[*keys, "id", "call", *labels])
        db = pd.read_csv(ROOT/"data/kcnq4_dbnsfp_region.tsv", sep="\t", header=None,
                         usecols=[0, 1, 2, 3, 4, 5, 13, 16],
                         names=[*keys, "aa1", "aa2", "aapos", "tx"])
        db["variant"] = [r.aa1 + dict(zip(r.tx.split(";"), r.aapos.split(";"))).get("ENST00000347132", "")
                         + r.aa2 for r in db.itertuples()]
        a = db[db.variant.isin(self.t.variant)].merge(raw, on=keys, validate="1:1")
        self.assertEqual(len(a), 4486)
        self.assertTrue(a.call.str.lower().eq(a[labels].idxmax(axis=1)).all())
        self.assertEqual((a.variant.value_counts() > 1).sum(), 339)
        self.assertEqual((a.groupby("variant").call.nunique() > 1).sum(), 8)
        means = a.groupby("variant")[labels].mean()
        self.assertEqual(len(means), 4079)
        observed = self.t.dropna(subset=["logofunc_call"]).set_index("variant").sort_index()
        self.assertTrue(observed.index.equals(means.index))
        self.assertTrue(observed.logofunc_call.eq(means.idxmax(axis=1)).all())
        np.testing.assert_allclose(observed[["logofunc_"+key for key in labels]], means, rtol=0, atol=1e-12)

    def test_magnitude_pairs(self):
        a = self.t.query("assay_class == 'current_enhanced'")
        b = self.t.query("assay_class == 'current_reduced' and current >= 0.25")
        pairs = a[["position","current","alphamissense"]].merge(
            b[["position","current","alphamissense"]], how="cross")
        ratio = pairs.current_x * pairs.current_y
        for k in (1.1, 1.2):
            sub = pairs[ratio.between(1/k, k)]
            got = self.out[f"fold_ratio_{k:.2f}"]["enhanced_vs_partial"]["AlphaMissense"]
            self.assertEqual(got["n_pairs"], len(sub))
            self.assertEqual(got["n_within_site_pairs"], (sub.position_x == sub.position_y).sum())
            expected = ((sub.alphamissense_x > sub.alphamissense_y)
                        + .5*(sub.alphamissense_x == sub.alphamissense_y)).mean()
            self.assertAlmostEqual(got["estimate"], expected)

    def test_table(self):
        t = self.table
        self.assertFalse(t.duplicated(["control_analysis", "control_contrast", "control_score"]).any())
        self.assertTrue(t.n_boot.between(.99*N_BOOT, N_BOOT).all())
        self.assertTrue((t.lo <= t.hi).all())
        for row in t.itertuples():
            record = self.out[row.control_analysis][row.control_contrast][row.control_score]
            for attr in ["estimate", "lo", "hi", "n_boot"]:
                self.assertAlmostEqual(record[attr], getattr(row, attr))


if __name__ == "__main__":
    unittest.main()
