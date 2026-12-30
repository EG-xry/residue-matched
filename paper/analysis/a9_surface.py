"""Reassess detection after restricting variant-only surface abundance (S13)."""
import argparse
import hashlib
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / 'supplement'
Q1 = ROOT / 'replication/kcnq1'
H2 = ROOT / 'replication/current'
RAW_Q1 = Q1 / 'KCNQ1Scores2_6.1.26.csv'
RAW_H2 = H2 / 'source/Ng2022_KCNH2_TableS1.xlsx'
Q1_SCORES = SUP / 'Table_S9a_kcnq1.csv'
H2_SCORES = H2 / 'kcnh2_variants.csv'
VARIANTS = SUP / 'Table_S13a_surface_variants.csv'
SUMMARY = SUP / 'Table_S13b_surface.csv'
OUTPUT = ROOT / 'results/surface.json'
SEED, B = 20261214, 5000
SCORES = ['AlphaMissense', 'ESM-1b', 'REVEL', 'CADD', 'MutPred2', 'PrimateAI', 'LoGoFunc']
GROUPS = ['low', 'reference', 'high']
RULES = ('q1_reference', 'ng_gt50', 'ng_gt61')
KEY = ['gene', 'panel', 'surface_rule', 'score', 'stage']
AUDIT = ['gene', 'variant', 'position', 'surface_source_row', 'surface_value', 'surface_class',
         'function_value', 'function_group', 'drug_flag', 'matched_status', 'extended_status', *RULES]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_checks():
    q1_manifest = json.loads((Q1 / 'sha256.json').read_text())
    h2_manifest = json.loads((H2 / 'source/sources.json').read_text())['sha256']
    for path, manifest in [(RAW_Q1, q1_manifest), (RAW_H2, h2_manifest)]:
        if digest(path) != manifest[path.name]:
            raise ValueError(f'Changed primary input: {path}')
    return {str(p.relative_to(ROOT)): digest(p) for p in (RAW_Q1, RAW_H2, Q1_SCORES, H2_SCORES)}


def function_group(value, lo, hi):
    return np.select([value.isna(), value < lo, value > hi], ['missing', 'low', 'high'], 'reference')


def kcnq1():
    raw = pd.read_csv(RAW_Q1)
    syn = raw.loc[raw.mut_type == 'synon', 'trafficking_score'].dropna()
    bounds = np.round(syn.mean() + np.array([-1.96, 1.96]) * syn.std(ddof=1), 3)
    assert len(syn) == 541 and tuple(bounds) == (.610, 1.290)
    t = raw.loc[raw.mut_type == 'missense'].copy()
    t['surface_source_row'] = t.index + 2
    s = pd.read_csv(Q1_SCORES).rename(columns=lambda c: c.removeprefix('q1_'))
    assert len(t) == 12223 and set(t.loc[t.function_score.notna(), 'mutation']) == set(s.mutation)
    d = t.merge(s, on='mutation', how='left', validate='one_to_one', suffixes=('', '_s9'))
    assert np.allclose(d.function_score, d.function_score_s9, equal_nan=True)
    assert d.position.dropna().eq(d.pos[d.position.notna()]).all()
    assert (d.mutation == d.orig + d.pos.astype(str) + d.new).all()
    d['gene'], d['variant'], d['position'] = 'KCNQ1', d.mutation, d.pos
    d['drug_flag'] = d.drugBindingTF
    assert d.loc[d.drug_flag, 'function_score'].isna().all()
    d['function_value'] = d.function_score
    d['function_group'] = function_group(d.function_score, .580, 1.391)
    assert d.function_group.equals(d.assay_class.fillna('missing').replace({'partial':'low', 'normal':'reference'}))
    d['surface_value'] = d.trafficking_score
    d['surface_class'] = np.select([d.surface_value.isna(), d.surface_value < bounds[0],
                                    d.surface_value > bounds[1]], ['missing', 'below', 'above'], 'reference')
    assert d.surface_class.value_counts().to_dict() == {
        'reference': 8130, 'below': 3654, 'above': 305, 'missing': 134}
    d['q1_reference'] = d.surface_class == 'reference'
    d['ng_gt50'], d['ng_gt61'] = None, None
    cols = ['alphamissense', 'esm1b_neg_llr', 'revel', 'cadd_phred', 'mutpred2', 'primateai', 'logofunc_path']
    d[SCORES] = d[cols]
    ok = d.am_db.notna()
    assert np.allclose(d.loc[ok, 'alphamissense'], d.loc[ok, 'am_db'], atol=1e-6, rtol=0)
    assert d[SCORES].notna().all(axis=1).equals(ok)
    for panel, unavailable in [('matched', ~ok), ('extended', d.alphamissense.isna())]:
        d[panel + '_status'] = np.select(
            [d.drug_flag, d.function_value.isna(), d.alphamissense.isna(), unavailable],
            ['drug_flag_no_function', 'missing_function', 'missing_AlphaMissense', 'outside_matched_panel'],
            'included')
    assert (d.matched_status == 'included').sum() == 3554
    assert (d.extended_status == 'included').sum() == 10957
    return d[AUDIT + SCORES]


def kcnh2():
    raw = pd.read_excel(RAW_H2, sheet_name='Table S1', header=3)
    t = raw.loc[raw.iloc[:, 0].notna()].copy()
    assert t.iloc[:, 0].tolist() == list(range(1, 459))
    t['surface_source_row'] = t.index + 5
    s = pd.read_csv(H2_SCORES)
    assert set(t.KCNH2) == set(s.hgvs_protein)
    d = t.merge(s, left_on='KCNH2', right_on='hgvs_protein', validate='one_to_one')
    assert np.allclose(d.current, pd.to_numeric(d['Current density']))
    assert (d.variant.str[1:-1].astype(int) == d.position).all()
    d['gene'], d['function_value'] = 'KCNH2', d.current
    d['function_group'] = function_group(d.current, .6084, 1.4884)
    assert d.function_group.equals(d.current_bin)
    x = pd.to_numeric(d.Trafficking)
    assert x.notna().all()
    d['surface_value'] = x
    d['surface_class'] = np.select([x <= .50, x <= .61], ['le50', 'gt50_le61'], 'gt61')
    assert d.surface_class.value_counts().to_dict() == {'le50': 189, 'gt50_le61': 26, 'gt61': 243}
    d['ng_gt50'], d['ng_gt61'] = x > .50, x > .61
    d['drug_flag'], d['q1_reference'] = None, None
    d['matched_status'], d['extended_status'] = 'included', 'not_applicable'
    d['esmdamage'], d['lgfdamage'] = -d.esm1b_llr, 1 - d.logofunc_neutral
    d[SCORES] = d[['alphamissense', 'esmdamage', 'revel', 'cadd_phred', 'mutpred2', 'primateai', 'lgfdamage']]
    assert d[SCORES].notna().all().all()
    return d[AUDIT + SCORES]


def per_site(data, scores):
    """Return counts and two arrays of within-site concordances, sites x predictors."""
    sites, idx = np.unique(data.position, return_inverse=True)
    x = data[scores].to_numpy(float)
    assert np.isfinite(x).all()
    labels = data.function_group.to_numpy()
    n = np.zeros((len(sites), 3), int)
    auc = np.full((len(sites), 2, len(scores)), np.nan)
    for i in range(len(sites)):
        subset = idx == i
        low, ref, high = [x[subset & (labels == label)] for label in GROUPS]
        n[i] = len(low), len(ref), len(high)
        for j, cases in enumerate([low, high]):
            if len(cases) and len(ref):
                delta = cases[:, None, :] - ref[None, :, :]
                auc[i, j] = ((delta > 0) + .5 * (delta == 0)).mean(axis=(0, 1))
    assert n.sum() == len(data)
    return sites, n, auc


def draws(k):
    # Resample the k contributing sites. Reusing indices pairs all scores and stages.
    return np.random.default_rng(SEED).integers(0, k, size=(B, k))


def estimates(x, take, weight=None):
    """Percentile bounds for each column based on the same site draws."""
    if weight is None:
        sampled = x[take].mean(axis=1)
    else:
        sampled = (x * weight[:, None])[take].sum(axis=1) / weight[take].sum(axis=1)[:, None]
    limits = np.quantile(sampled, [.025, .975], axis=0)
    return np.stack([np.average(x, axis=0, weights=weight), *limits], axis=1)


def pairwise(n, auc):
    """Two-class estimates use all sites with either contrast and van Elteren weights."""
    out = {}
    for i, (tail, j) in enumerate([('low', 0), ('high', 2)]):
        ok = (n[:, j] > 0) & (n[:, 1] > 0)
        a, b = n[ok, j], n[ok, 1]
        v = estimates(auc[ok, i], draws(len(a)), a*b/(1+a+b))
        out[f'pair_{tail}_sites'] = [len(a)] * len(v)
        for field, values in zip(('auc', 'lo', 'hi'), v.T):
            out[f'pair_{tail}_{field}'] = values
    return out


def compare(data, gene, panel, rule):
    scores = SCORES if panel == 'matched' else ['AlphaMissense']
    pool = data[data[panel + '_status'] == 'included']
    retained = pool[pool[rule].astype(bool)]
    base_sites, base_n, base_auc = per_site(pool, scores)
    post_sites, post_n, post_auc = per_site(retained, scores)
    eligible = (post_n > 0).all(axis=1)
    before = np.isin(base_sites, post_sites[eligible])
    assert np.array_equal(base_sites[before], post_sites[eligible])
    assert (base_n[before] >= post_n[eligible]).all()
    original = (base_n > 0).all(axis=1)
    assert original[before].all() and eligible.any()
    prior = base_auc[before, 0] - base_auc[before, 1]
    stages = [('baseline', base_n, base_auc, original),
              ('same_sites_before', base_n, base_auc, before),
              ('same_sites_after', post_n, post_auc, eligible)]
    for stage, counts, values, ok in stages:
        k = int(ok.sum())
        take = draws(k)
        low, high = values[ok, 0], values[ok, 1]
        gap = low - high
        assert np.isfinite(gap).all()
        summaries = {'low_auc': estimates(low, take), 'high_auc': estimates(high, take),
                     'low_minus_high': estimates(gap, take)}
        if stage == 'same_sites_after':
            summaries['paired_change'] = estimates(gap - prior, take)
        extras = {} if stage == 'same_sites_before' else pairwise(counts, values)
        for i, score in enumerate(scores):
            row = dict(gene=gene, panel=panel, surface_rule=rule, score=score, stage=stage)
            if stage != 'same_sites_before':
                row.update({'pool_'+g:int(c) for g, c in zip(GROUPS, counts.sum(axis=0))})
            row['n_sites'] = k
            row.update({'n_'+g:int(c) for g, c in zip(GROUPS, counts[ok].sum(axis=0))})
            for field, prefix in [('low_auc','low_'), ('high_auc','high_'), ('low_minus_high',''),
                                  ('paired_change','change_')]:
                cols = [field, prefix + 'lo', prefix + 'hi']
                row.update(zip(cols, summaries[field][i] if field in summaries else [None]*3))
            row.update(n_boot=B, sparse=k < 10)
            row.update({name:values[i] for name, values in extras.items()})
            yield row


def validate(summary):
    assert len(summary) == 66 and not summary.duplicated(KEY).any()
    assert np.allclose(summary.low_auc - summary.high_auc, summary.low_minus_high)
    pivot = summary.pivot(index=KEY[:-1], columns='stage', values='low_minus_high')
    change = summary[summary.stage == 'same_sites_after'].set_index(KEY[:-1]).paired_change
    assert np.allclose(change.sort_index(), (pivot.same_sites_after - pivot.same_sites_before).sort_index())
    # Cross-check against independently generated S9b. S11 is built later.
    q = pd.read_csv(SUP / 'Table_S9b_kcnq1_auroc.csv')
    base = summary[(summary.gene == 'KCNQ1') & (summary.stage == 'baseline')]
    for r in base.itertuples():
        key = 'snv' if r.panel == 'matched' else 'all'
        old = q[(q.q1_set == key) & (q.q1_score == r.score)].set_index(['q1_comparison','q1_contrast'])
        for scope, contrast, computed in [('common','low_minus_high',r.low_minus_high),
                                          ('within','low_normal',r.pair_low_auc),
                                          ('within','high_normal',r.pair_high_auc)]:
            assert np.isclose(old.loc[(scope, contrast), 'q1_estimate'], computed, atol=1e-12, rtol=0)


def check_shared_ranks(summary, q, h):
    """Check the three-class analysis independently with midrank sums and draw counts."""
    for (panel, rule), rows in summary.groupby(['panel', 'surface_rule']):
        data = q if rule == 'q1_reference' else h
        scores = ['AlphaMissense'] if panel == 'extended' else SCORES
        base = data[data[panel + '_status'] == 'included']
        if rule == 'q1_reference':
            passed = base.surface_value.between(.610, 1.290)
        else:
            passed = base.surface_value > (.50 if rule == 'ng_gt50' else .61)
        post = base[passed]
        sites = post.groupby('position').function_group.nunique()
        before = base[base.position.isin(sites[sites == 3].index)]
        for stage, df in [('baseline', base), ('same_sites_before', before), ('same_sites_after', post)]:
            observed = rows[rows.stage == stage].set_index('score').loc[scores]
            pairs = []
            for _, g in df.groupby('position'):
                if g.function_group.nunique() < 3:
                    continue
                ref = g[g.function_group == 'reference'][scores].to_numpy()
                def rank_auc(label):
                    cases = g[g.function_group == label][scores].to_numpy()
                    a, b = len(cases), len(ref)
                    ranks = rankdata(np.vstack([cases, ref]), axis=0, method='average')
                    return (ranks[:a].sum(axis=0) - a*(a+1)/2) / (a*b)
                pairs.append([rank_auc('low'), rank_auc('high')])
            assert (observed.n_sites == len(pairs)).all()
            low, high = np.stack(pairs).transpose(1, 0, 2)
            assert np.allclose(low.mean(axis=0), observed.low_auc)
            assert np.allclose(high.mean(axis=0), observed.high_auc)
            if stage == 'same_sites_before':
                prior = low - high
            elif stage == 'same_sites_after':
                k = len(pairs)
                rng = np.random.default_rng(SEED)
                counts = np.array([np.bincount(rng.choice(k, k), minlength=k) for _ in range(B)])
                changes = (counts @ (low - high - prior)) / k
                limits = np.percentile(changes, [2.5, 97.5], axis=0)
                assert np.allclose(limits.T, observed[['change_lo', 'change_hi']], atol=1e-12, rtol=0)


def check_files(variants, summary, result):
    for path, frame in [(VARIANTS, variants), (SUMMARY, summary)]:
        expected = pd.read_csv(StringIO(frame.to_csv(index=False)))
        pd.testing.assert_frame_equal(pd.read_csv(path), expected, atol=1e-12, rtol=0)
    stored = json.loads(OUTPUT.read_text())
    for key in result.keys() - {'rows'}:
        assert stored[key] == result[key], key
    pd.testing.assert_frame_equal(pd.DataFrame(stored['rows']), summary, check_dtype=False,
                                  check_like=True, atol=1e-12, rtol=0)
    s11 = pd.read_csv(SUP / 'Table_S11_channel_comparisons.csv')
    shared = s11[s11.comparison_scope == 'shared_equal']
    comparison = summary[(summary.stage == 'baseline') & (summary.panel == 'matched')].merge(
        shared, on=['gene', 'score'], validate='many_to_one', suffixes=('', '_s11'))
    assert len(comparison) == 21
    assert np.allclose(comparison.low_minus_high, comparison.low_minus_high_s11, atol=1e-12, rtol=0)
    assert (comparison.n_sites == comparison.low_sites).all()
    print('Verified S13a, S13b and surface.json. Original detection gaps agree with S9b and S11.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Recompute in memory and verify after the document build')
    args = parser.parse_args()
    provenance = source_checks()
    q, h = kcnq1(), kcnh2()
    rows = []
    for data, gene, panel, rule in [(q, 'KCNQ1', 'extended', 'q1_reference'),
                                    (q, 'KCNQ1', 'matched', 'q1_reference'),
                                    (h, 'KCNH2', 'matched', 'ng_gt50'),
                                    (h, 'KCNH2', 'matched', 'ng_gt61')]:
        rows.extend(compare(data, gene, panel, rule))
    summary = pd.DataFrame(rows)
    validate(summary)
    variants = pd.concat([q[AUDIT], h[AUDIT]], ignore_index=True)
    assert len(variants) == 12681 and not variants.duplicated(['gene','variant']).any()
    counts = {gene:{field:d[field].value_counts().to_dict() for field in
                    ['surface_class','function_group','matched_status','extended_status']}
              for gene, d in variants.groupby('gene')}
    result = dict(variants=len(variants), provenance=provenance, counts=counts,
                  settings=dict(seed=SEED, draws=B, surface_synonymous_n=541, q1_reference=[.610,1.290],
                                ng_gt50=.50, ng_gt61=.61, sparse_below=10),
                  rows=summary.astype(object).where(summary.notna(), None).to_dict('records'))
    if args.check:
        check_shared_ranks(summary, q, h)
        check_files(variants, summary, result)
    else:
        variants.to_csv(VARIANTS, index=False)
        summary.to_csv(SUMMARY, index=False)
        OUTPUT.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
        print(summary[summary.score == 'AlphaMissense'][KEY + ['n_sites','low_minus_high',
                                                              'lo','hi','paired_change']].to_string(index=False))


if __name__ == '__main__':
    main()
