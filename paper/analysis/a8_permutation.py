"""Condition pooled detection AUROCs on the assay class counts at each residue.

Run after the assay tables S2, S3, S9a, S9b, S10a and S10b have been written.
See PERMUTATION.md for the estimand and interpretation.
"""
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / 'supplement'
N_PERMUTATIONS = 50_000
SEED = 20261214

SCORES = {
    'AlphaMissense': 'alphamissense', 'ESM-1b': 'esm1b_neg_llr', 'REVEL': 'revel',
    'CADD': 'cadd_phred', 'MutPred2': 'mutpred2', 'PrimateAI': 'primateai',
    'LoGoFunc': 'logofunc_path',
}
DATASETS = [('KCNQ4', 'main'), ('KCNH2', 'main'), ('KCNQ1', 'main'), ('KCNQ1', 'extended')]


@lru_cache(maxsize=None)
def choices(n, k):
    """All equally likely index sets for the smaller class at one residue."""
    return np.array(list(combinations(range(n), k)), dtype=np.intp)


def permute(sites, positive, scores, rng, n_draws):
    """Use the same label assignments for each score column on a common sample."""
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if not n_pos or not n_neg or not np.isfinite(scores).all():
        raise ValueError('Require two nonempty classes and finite predictor values')
    # The ranks are global within this two-class comparison and never change.
    ranks = rankdata(scores, method='average', axis=0)
    offset = n_pos * (n_pos + 1) / 2
    denominator = n_pos * n_neg
    obs = (ranks[positive].sum(axis=0) - offset) / denominator
    expected = np.zeros(scores.shape[1])
    variance = np.zeros_like(expected)
    sums = np.zeros((n_draws, scores.shape[1]))
    mixed_sites = mixed_pos = mixed_neg = 0
    positions = np.unique(sites)
    for pos in positions:
        here = sites == pos
        r = ranks[here]
        n = len(r)
        k = int(positive[here].sum())
        if n > 19:
            raise ValueError(f'Unexpected number of substitutions at position {pos}: {n}')
        if k == 0:
            continue
        if k == n:
            # This residue cannot be relabelled, but its ranks still enter every AUROC.
            fixed = r.sum(axis=0)
            expected += fixed
            sums += fixed
            continue
        mixed_sites += 1
        mixed_pos += k
        mixed_neg += n - k
        expected += k * r.mean(axis=0)
        variance += k * (n - k) / n * r.var(axis=0, ddof=1)
        # Choosing a uniform k-subset gives exactly the label-shuffle distribution.
        # Draw the smaller class, taking its complement when that class is reference.
        ix = choices(n, min(k, n - k))
        possible = r[ix].sum(axis=1)
        if k > n - k:
            possible = r.sum(axis=0) - possible
        sums += possible[rng.integers(len(possible), size=n_draws)]
    draws = (sums - offset) / denominator
    expected = (expected - offset) / denominator
    sd = np.sqrt(variance) / denominator
    counts = dict(n_pos=n_pos, n_neg=n_neg, n_sites=len(positions),
                  mixed_sites=mixed_sites, mixed_pos=mixed_pos, mixed_neg=mixed_neg)
    return counts, obs, expected, sd, draws


def data(gene, dataset):
    """Apply the published detection definitions, including assay-specific coverage."""
    # Preserve the original allele averages. Default parsing can create extra ties.
    if gene == 'KCNQ4':
        d = pd.read_csv(SUP / 'Table_S2_kcnq4_assay_variants.csv', float_precision='round_trip')
        labels = d.assay_class.map({'current_reduced': 'low', 'current_enhanced': 'high',
                                    'normal': 'reference'})
        # Normal-current variants with shifted activation are outside both contrasts.
        d['category'] = labels
    elif gene == 'KCNH2':
        d = pd.read_csv(SUP / 'Table_S10a_kcnh2_variants.csv', float_precision='round_trip')
        d.columns = d.columns.str.removeprefix('h2_')
        d['category'] = d.current_bin
    else:
        d = pd.read_csv(SUP / 'Table_S9a_kcnq1.csv', float_precision='round_trip')
        d.columns = d.columns.str.removeprefix('q1_')
        d = d.rename(columns={'mutation': 'variant', 'neutral': 'logofunc_neutral'})
        if dataset == 'main':
            d = d.loc[d.snvs.notna()].copy()
        d['category'] = d.assay_class.replace({'partial': 'low', 'normal': 'reference'})
    if gene != 'KCNQ1':
        d['esm1b_neg_llr'] = -d.esm1b_llr
    d['logofunc_path'] = 1 - d.logofunc_neutral
    if d.variant.duplicated().any() or d.position.isna().any():
        raise ValueError(f'Check substitution identifiers and positions in {gene}')
    return d.sort_values(['position', 'variant']).reset_index(drop=True)


def run_contrast(d, gene, dataset, side, seed):
    """Drop the opposite tail before ranks, class counts or permutations are formed."""
    df = d[d.category.isin([side, 'reference'])]
    scores = ['AlphaMissense'] if dataset == 'extended' else list(SCORES)
    # In KCNQ4 the six non-AlphaMissense predictors lack start-codon substitutions.
    coverage = {}
    for name in scores:
        available = df[SCORES[name]].notna().to_numpy()
        coverage.setdefault(available.tobytes(), []).append(name)
    rows, diagnostics = [], []
    for names, stream in zip(coverage.values(), seed.spawn(len(coverage))):
        subset = df.dropna(subset=[SCORES[names[0]]])
        x = subset[[SCORES[name] for name in names]].to_numpy(float)
        y = subset.category.eq(side).to_numpy(bool)
        counts, obs, expected, sd, draws = permute(
            subset.position.to_numpy(), y, x, np.random.default_rng(stream), N_PERMUTATIONS)
        lo, hi = np.quantile(draws, [.025, .975], axis=0, method='linear')
        err = np.abs(draws.mean(axis=0) - expected)
        se = sd / np.sqrt(N_PERMUTATIONS)
        if (err > 6 * se + 1e-12).any():
            raise ValueError(f'Permutation mean differs from analytic mean for {gene} {side}')
        for i, name in enumerate(names):
            key = dict(gene=gene, dataset=dataset, score=name, contrast=f'{side}_vs_reference')
            rows.append(dict(**key, **counts, observed_auroc=float(obs[i]),
                             expected_auroc=float(expected[i]), null_lo=float(lo[i]),
                             null_hi=float(hi[i]), observed_minus_expected=float(obs[i] - expected[i]),
                             n_permutations=N_PERMUTATIONS))
            diagnostics.append(dict(**key, null_sd=float(sd[i]), mean_abs_error=float(err[i]),
                                    mean_mcse=float(se[i])))
    return rows, diagnostics


def validate(rows):
    """Check observed pooled AUROCs and sample counts against the three main analyses."""
    q4 = pd.read_csv(SUP / 'Table_S3_kcnq4_auroc.csv')
    h2 = pd.read_csv(SUP / 'Table_S10b_kcnh2_auroc.csv')
    q1 = pd.read_csv(SUP / 'Table_S9b_kcnq1_auroc.csv')
    errors = []
    for r in rows:
        gene, score, contrast = r['gene'], r['score'], r['contrast']
        side = contrast.split('_')[0]
        if gene == 'KCNQ4':
            label = ('reduced' if side == 'low' else 'enhanced') + '_vs_normal'
            table = q4[q4.score.eq(score)]
            pooled = table[table.set.eq('all') & table.contrast.eq('current_' + label)]
            within = table[table.set.eq('within_residue') & table.contrast.eq(label)]
            auc, sites = 'auroc', 'residues'
        elif gene == 'KCNH2':
            table = h2[h2.h2_rule.eq('sqrt_2sd') & h2.h2_score.eq(score)
                       & h2.h2_contrast.eq(contrast)].copy()
            table.columns = table.columns.str.removeprefix('h2_')
            pooled, within = table[table.scope.eq('pooled')], table[table.scope.eq('within_residue')]
            auc, sites = 'auroc', 'residues'
        else:
            subset = 'snv' if r['dataset'] == 'main' else 'all'
            table = q1[q1.q1_set.eq(subset) & q1.q1_score.eq(score)
                       & q1.q1_contrast.eq(side + '_normal')]
            pooled = table[table.q1_comparison.eq('pooled')]
            within = table[table.q1_comparison.eq('within')]
            auc, sites = 'q1_estimate', 'n_sites'
        # .item() enforces a unique matching row.
        delta = abs(float(pooled[auc].item()) - r['observed_auroc'])
        errors.append(delta)
        actual = [r[k] for k in ('n_pos', 'n_neg', 'mixed_pos', 'mixed_neg', 'mixed_sites')]
        target = [pooled.n_pos.item(), pooled.n_neg.item(), within.n_pos.item(),
                  within.n_neg.item(), within[sites].item()]
        if delta > 1e-12 or actual != target:
            raise ValueError(f'Pooled AUROC or support mismatch: {r}, {target}, delta {delta}')
    return dict(rows_checked=len(rows), max_abs_auroc_error=max(errors),
                tables=['S3', 'S10b', 'S9b'], pooled_and_mixed_counts_match=True)


def main():
    rows, checks = [], []
    root = np.random.SeedSequence(SEED)
    for gene, dataset in DATASETS:
        frame = data(gene, dataset)
        for side in ['low', 'high']:
            block, diagnostics = run_contrast(frame, gene, dataset, side, root.spawn(1)[0])
            rows.extend(block)
            checks.extend(diagnostics)
    validation = validate(rows)
    validation['permutation_means'] = checks
    meta = dict(n_permutations=N_PERMUTATIONS, seed=SEED, generator='PCG64',
                quantiles=[.025, .975], quantile_method='linear',
                null='Independently exchange the two labels within each residue at fixed class counts.',
                statistic='Pooled AUROC with tied midranks and altered class positive.')
    out = dict(metadata=meta, validation=validation, rows=rows)
    (ROOT / 'results' / 'permutation.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    table = pd.DataFrame(rows)
    table.to_csv(SUP / 'Table_S12_permutation.csv', index=False)
    print(f"Validated {len(rows)} pooled AUROCs, max error {validation['max_abs_auroc_error']:.2g}")
    print(table[table.score.eq('AlphaMissense')].to_string(index=False))


if __name__ == '__main__':
    main()
