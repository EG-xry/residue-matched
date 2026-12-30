"""Run after current.py. Check source linkage, site weighting and paired estimates."""
import json
import unittest
import numpy as np
import pandas as pd
from current import ROOT, SRC, classify, load, sha, Comparison


class TestCurrent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pd.read_csv(ROOT / 'kcnh2_variants.csv')
        cls.t = pd.read_csv(ROOT / 'kcnh2_auroc.csv')
        cls.b = pd.read_csv(ROOT / 'kcnh2_differences.csv')
        cls.s = pd.read_csv(ROOT / 'support.csv').set_index('rule')

    def test_inputs(self):
        self.assertEqual(sha(SRC / 'Thomson2024.xlsx'),
                         '90be5651e7a7f0330a42fcae0981a681faaba6dfcf3651ca61643e8bc6bd2b73')
        pd.testing.assert_frame_equal(load(), self.d, check_exact=False, atol=1e-12)
        self.assertEqual(self.d.n_snv.sum(), 501)
        self.assertEqual((self.d.n_snv>1).sum(), 38)
        self.assertEqual(self.d.current_bin.value_counts().to_dict(),
                         {'reference':245, 'low':190, 'high':23})
        self.assertEqual((self.d.current<.32).sum(), 126)
        self.assertEqual((self.d.current>2.08).sum(), 0)
        self.assertEqual(self.s.at['sqrt_2sd','all_three_sites'], 15)
        self.assertEqual(self.s.at['ng_loss','reference'], 268)
        self.assertEqual(classify(np.array([.6084, 1.4884]),'sqrt_2sd').tolist(),
                         ['reference','reference'])
        self.assertEqual(classify(np.array([.61]),'ng_loss')[0], 'low')
        p = self.d[['logofunc_neutral','logofunc_gof','logofunc_lof']]
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertTrue((p.idxmax(axis=1)=='logofunc_'+self.d.logofunc_call).all())
        self.assertEqual((self.d.logofunc_call=='lof').sum(),453)

    def test_alpha(self):
        # Independently enumerate the cross-group pairs in each stratum.
        for group in ('low','high'):
            sub = self.t[(self.t.score=='AlphaMissense') & (self.t.rule=='sqrt_2sd')
                         & (self.t.contrast==group+'_vs_reference')].set_index('scope')
            for scope in ('within_residue','common_sites_equal'):
                counts = np.zeros(4)
                total = denom = 0.
                for _, site in self.d.groupby('position'):
                    a = site[site.current_bin==group].alphamissense
                    b = site[site.current_bin=='reference'].alphamissense
                    if not len(a)*len(b): continue
                    if scope=='common_sites_equal' and site.current_bin.nunique()<3: continue
                    weight = 1 if scope=='common_sites_equal' else len(a)*len(b)/(1+len(a)+len(b))
                    counts += [len(a),len(b),1,len(a)*len(b)]
                    total += weight*np.mean([.5 if u==v else float(u>v) for u in a for v in b])
                    denom += weight
                self.assertAlmostEqual(total/denom,sub.loc[scope,'auroc'])
                np.testing.assert_array_equal(counts,sub.loc[scope,['n_pos','n_neg','residues','pairs']])

    def test_bootstrap_multiplicity_and_ties(self):
        # Both sites have one positive and one comparator. Repeat one to test resampling.
        site = np.array([0,0,1,1])
        score = np.array([1.,1.,3.,2.])
        draw = np.array([[2,0],[0,2],[1,1],[2,1]],float)
        v = Comparison(site, np.array([True,False]*2), np.array([False,True]*2), draw)
        np.testing.assert_allclose(v.measure(score,'pooled')[-1],[.5,1,.625,5/9])
        np.testing.assert_allclose(v.measure(score,'within_residue')[-1],[.5,1,.75,2/3])

    def test_paired(self):
        t = self.t[self.t.rule=='sqrt_2sd'].set_index(['score','contrast','scope'])
        self.assertTrue(t.index.is_unique)
        for row in self.b.itertuples():
            a = t.at[(row.score_a,row.contrast_a,row.scope),'auroc']
            b = t.at[(row.score_b,row.contrast_b,row.scope),'auroc']
            self.assertAlmostEqual(a,row.auc_a)
            self.assertAlmostEqual(b,row.auc_b)
            self.assertAlmostEqual(a-b,row.difference)
        B = json.loads((ROOT/'summary.json').read_text())['B']
        self.assertTrue((self.b.valid_bootstraps==B).all())
        self.assertTrue(self.t.valid_bootstraps.between(.95*B,B).all())


if __name__=='__main__':
    unittest.main()
