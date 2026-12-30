"""Align paired AUROC differences. The underlying scales are assay specific."""
import pandas as pd
from pathlib import Path

SCOPES = [
    # Common label, KCNQ4, KCNH2, KCNQ1
    ('pooled', 'all', 'pooled', 'pooled'),
    ('eligible_pool', 'eligible_pool', 'eligible_pool', 'eligible'),
    ('within_residue', 'same_site', 'within_residue', 'within'),
    ('shared_equal', 'common_sites', 'common_sites_equal', 'common')
]

def export(base, sources, predictors):
    c, h, q = sources['C'], sources['H'], sources['Q']['snv']
    rows = []
    for label, cq, hq, qq in SCOPES:
        for m in predictors:
            for gene, result, field in [
                ('KCNQ4', c[cq]['reduced_minus_enhanced'][m], 'estimate'),
                ('KCNH2', h['diff'][hq]['low_vs_reference'][m], 'difference'),
                ('KCNQ1', q[qq]['low_minus_high'][m], 'estimate')
            ]:
                if gene == 'KCNQ4':
                    a, b = [c[cq][k+'_vs_normal'][m] for k in ('reduced','enhanced')]
                    sites = a['n_sites'], b['n_sites']
                    point = a['estimate'] - b['estimate']
                elif gene == 'KCNH2':
                    a, b = [h['sqrt_2sd'][hq][k+'_vs_reference'][m] for k in ('low','high')]
                    sites = a['residues'], b['residues']
                    point = a['auroc'] - b['auroc']
                elif label == 'shared_equal':
                    sites = (result['n_sites'],)*2
                    point = result[field]  # independent pair enumeration in analysis/verify_external.py
                else:
                    a, b = [q[qq][k+'_normal'][m] for k in ('low','high')]
                    sites = a['n_sites'], b['n_sites']
                    point = a['estimate'] - b['estimate']
                assert abs(point-result[field]) < 1e-10
                if label == 'shared_equal':
                    assert sites[0] == sites[1] == (13 if gene == 'KCNQ1' else 15)
                if label in ('shared_equal','within_residue'):
                    assert point > 0
                rows.append(dict(gene=gene, comparison_scope=label, score=m, low_sites=sites[0],
                                 high_sites=sites[1], low_minus_high=result[field], lo=result['lo'],
                                 hi=result['hi'], n_boot=result.get('n_boot',result.get('valid_bootstraps'))))
    table = pd.DataFrame(rows)
    assert len(table)==84 and table.notna().all().all()
    table.to_csv(Path(base)/'supplement/Table_S11_channel_comparisons.csv',index=False)
    return table
