"""Independent checks of the conditional null and S12 output."""
import json
import unittest
from itertools import combinations, product

import numpy as np
import pandas as pd

from a8_permutation import (DATASETS, N_PERMUTATIONS, ROOT, SCORES, SUP,
                            permute, run_contrast, validate)


class Exhaustive:
    """Give permute each joint assignment once instead of drawing random indices."""
    def __init__(self, sizes):
        self.rows = iter(np.array(list(product(*(range(n) for n in sizes)))).T)

    def integers(self, high, size):
        result = next(self.rows)
        if len(result) != size or max(result) + 1 != high:
            raise ValueError('Unexpected site or number of assignments')
        return result


def brute_auc(values, labels):
    diff = values[labels, None, :] - values[~labels, :][None, :, :]
    return ((diff > 0) + .5 * (diff == 0)).mean(axis=(0, 1))


class PermutationTests(unittest.TestCase):
    def test_enumerate_all_assignments(self):
        # Three mixed residues, then an all-positive and an all-negative residue.
        # Ties span positions, and the larger class changes between sites.
        sites = np.repeat(np.arange(5), [3, 3, 4, 1, 2])
        y = np.array([1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0], bool)
        x = np.array([[5, 1, 2, 3, 2, 2, 1, 3, 1, 4, 1, 2, 0],
                      [9, 2, 3, 2, 4, 6, 3, 7, 4, 2, 6, 7, 9]]).T
        alternatives = []
        for pos in np.unique(sites):
            ix = np.flatnonzero(sites == pos)
            alternatives.append(list(combinations(ix, int(y[ix].sum()))))
        exact = []
        for joint in product(*alternatives):
            labels = np.zeros_like(y)
            labels[np.concatenate([np.asarray(a, dtype=int) for a in joint])] = True
            exact.append(brute_auc(x, labels))
        exact = np.asarray(exact)
        counts, obs, expected, sd, draws = permute(sites, y, x, Exhaustive([3, 3, 6]), len(exact))
        self.assertEqual(counts, dict(n_pos=6, n_neg=7, n_sites=5, mixed_sites=3,
                                      mixed_pos=5, mixed_neg=5))
        np.testing.assert_allclose(obs, brute_auc(x, y), atol=1e-15)
        np.testing.assert_allclose(expected, exact.mean(axis=0), atol=1e-15)
        np.testing.assert_allclose(sd, exact.std(axis=0), atol=1e-15)
        self.assertEqual(sorted(map(tuple, draws)), sorted(map(tuple, exact)))

    def test_fixed_or_tied_scores(self):
        positions = np.array([1, 1, 2, 2])
        labels = np.array([True, True, False, False])
        x = np.array([[1, 0], [1, 0], [0, 0], [0, 0]])
        counts, obs, expected, sd, draws = permute(positions, labels, x, Exhaustive([]), 20)
        self.assertEqual(counts['mixed_sites'], 0)
        np.testing.assert_equal(expected, [1, .5])
        np.testing.assert_equal(obs, expected)
        np.testing.assert_equal(sd, [0, 0])
        np.testing.assert_equal(draws, np.tile(expected, (20, 1)))

    def test_exclusion_of_other_classes_and_missing_values(self):
        d = pd.DataFrame(dict(position=[1, 1, 1, 1, 2, 2],
                              category=['high', 'reference', 'low', 'other', 'high', 'reference'],
                              alphamissense=[3, 1, 0, 2, np.nan, 1]))
        row = run_contrast(d, 'KCNQ1', 'extended', 'high', np.random.SeedSequence(0))[0][0]
        self.assertEqual((row['n_pos'], row['n_neg'], row['mixed_sites']), (1, 2, 1))
        self.assertEqual(row['observed_auroc'], 1)
        self.assertEqual(row['expected_auroc'], .625)

    def test_outputs(self):
        out = json.loads((ROOT / 'results' / 'permutation.json').read_text())
        table = pd.read_csv(SUP / 'Table_S12_permutation.csv', float_precision='round_trip')
        self.assertEqual(table.to_dict('records'), out['rows'])
        wanted = {(gene, subset, score, contrast)
                  for gene, subset in DATASETS
                  for score in (['AlphaMissense'] if subset == 'extended' else SCORES)
                  for contrast in ['low_vs_reference', 'high_vs_reference']}
        self.assertEqual(set(zip(table.gene, table.dataset, table.score, table.contrast)), wanted)
        self.assertEqual(len(table), 44)
        self.assertTrue((table.n_permutations == N_PERMUTATIONS).all())
        self.assertTrue(((table.null_lo >= 0) & (table.null_hi <= 1)
                         & (table.null_lo <= table.null_hi)).all())
        np.testing.assert_equal((table.observed_auroc - table.expected_auroc).to_numpy(),
                                table.observed_minus_expected.to_numpy())
        self.assertLess(validate(out['rows'])['max_abs_auroc_error'], 1e-12)


if __name__ == '__main__':
    unittest.main()
