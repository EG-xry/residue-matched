"""Audit historical panel outputs independently of the original assembly code.

Run after a3 using python3 analysis/test_a3_panel.py.
"""
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parents[1]


class PanelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = pd.read_csv(BASE/"supplement/Table_S1_panel_variants.csv")
        cls.b = pd.read_csv(BASE/"supplement/Table_S5_benign_variants.csv")
        cls.a = pd.read_csv(BASE/"supplement/Table_S4b_panel_variant_selection.csv")
        cls.scenarios = pd.read_csv(BASE/"supplement/Table_S4c_panel_sensitivity.csv").set_index("panel_rule")
        cls.saved = json.loads((BASE/"results/panel_numbers.json").read_text())

    def test_panel_thresholds(self):
        for table in [self.p, self.a]:
            p = table[["LoGoFunc_GOF", "LoGoFunc_LOF", "LoGoFunc_neutral"]]
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
            self.assertTrue(p.idxmax(axis=1).str.lower().eq("logofunc_"+table.logofunc_class_call).all())
        # Independently check thresholds against the local extraction of Stein et al. Table S7.
        ref = pd.read_csv(BASE/"external/panel/logofunc_table_s7_cutoffs.csv").set_index("gene")
        for row in pd.concat([self.p, self.b], ignore_index=True).itertuples():
            self.assertEqual(row.pred_v2p, "pathogenic" if row.v2p_pathogenic >= .3985216152439556 else "benign")
            probs = dict(neutral=row.LoGoFunc_neutral, gof=row.LoGoFunc_GOF, lof=row.LoGoFunc_LOF)
            label = max(probs, key=probs.get)
            self.assertAlmostEqual(sum(probs.values()), 1)
            if row.gene == "TRPC6":
                self.assertNotIn("TRPC6", ref.index)
                bound = .55 if label == "neutral" else .70
            else:
                bound = ref.at[row.gene, label+"_lower"]
            expected = "ambiguous"
            if probs[label] >= bound:
                if label == "neutral":
                    expected = "benign"
                elif probs[label]-probs["neutral"] >= .05:
                    expected = "pathogenic"
            self.assertEqual(row.pred_logofunc_path, expected)

    def test_exact_results(self):
        # Reconstruct every exact two-sided test using tied rank sums.
        raw = {"LoGoFunc": 1-self.p.LoGoFunc_neutral, "ESM-1b": self.p.esm1b_negative_llr,
               "CADD": self.p.cadd_score, "AlphaMissense": self.p.alphamissense_score,
               "REVEL": self.p.revel_score, "PrimateAI": self.p.primateai_score,
               "MutPred2": self.p.mutpred2_score, "V2P": self.p.v2p_pathogenic,
               "EVE": self.p.eve_score_asm}
        results = pd.read_csv(BASE/"results/panel_within_gene.csv")
        self.assertEqual(len(results), 27)
        for row in results.itertuples():
            y = raw[row.method]
            mask = self.p.gene.eq(row.gene) & y.notna()
            rank = rankdata(y[mask])
            gof = self.p.mechanism_label[mask].eq("GoF").to_numpy()
            k, n = int(gof.sum()), len(rank)
            observed = rank[gof].sum()
            sums = np.array([sum(rank[list(ix)]) for ix in itertools.combinations(range(n), k)])
            center = k*(n+1)/2
            exact = (np.abs(sums-center) >= abs(observed-center)).mean()
            self.assertAlmostEqual(exact, row.p_exact)
            tails = np.abs(sums-center)
            self.assertAlmostEqual((tails == tails.max()).mean(), row.min_achievable_p)
            self.assertAlmostEqual((observed-k*(k+1)/2)/(k*(n-k)), row.auroc)
        # Benjamini-Hochberg by a direct minimum over all following ranks.
        ordered = results.sort_values("p_exact").reset_index()
        adj = ordered.p_exact*len(ordered)/np.arange(1, len(ordered)+1)
        expected = [min(1., adj[i:].min()) for i in range(len(adj))]
        np.testing.assert_allclose(expected, ordered.q_bh)
        self.assertAlmostEqual(self.saved["within_gene_best_q"], min(expected))

    def test_panel_sensitivity(self):
        p = self.a[self.a.included].copy()
        add = self.a[(self.a.gene == "TRPC6") & (self.a.protein_change == "R895L")].copy()
        self.assertEqual(len(add), 1)
        self.assertFalse(add.included.any())
        add["label"] = "GoF"
        unanimous = pd.concat([p, add], ignore_index=True)
        held_out = unanimous[unanimous.endpoint_note.isna()]
        unique = p.groupby(["gene", "protein_change", "label"], as_index=False)[
            ["LoGoFunc_GOF", "LoGoFunc_LOF", "LoGoFunc_neutral"]].mean()
        for key, frame in [("historical", p), ("disorder_only", unanimous),
                           ("omit_disputed", held_out), ("unique_protein", unique)]:
            records = self.scenarios.loc[key]
            self.assertEqual(records.n, len(frame))
            nmajority, nlogo, losses, correct = 0, 0, 0, 0
            for _, d in frame.groupby("gene"):
                nmajority += d.label.value_counts().max()
                pred = d[["LoGoFunc_GOF", "LoGoFunc_LOF", "LoGoFunc_neutral"]].idxmax(axis=1)
                matches = pred.str.lower().eq("logofunc_"+d.label.str.lower())
                nlogo += matches.sum()
                if d.label.nunique() == 2:
                    losses += (d.label == "LoF").sum()
                    correct += (matches & d.label.eq("LoF")).sum()
            self.assertEqual(records.logofunc_correct, nlogo)
            self.assertEqual(records.gene_majority_correct, nmajority)
            self.assertEqual(records.mixed_lof, losses)
            self.assertEqual(records.mixed_lof_correct, correct)
            self.assertEqual(self.saved["sensitivity"][key]["n"], records.n)


if __name__ == "__main__":
    unittest.main()
