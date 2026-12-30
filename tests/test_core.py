"""Tests of the residue matched statistics.

Run from the software folder:  python3 -m pytest -q
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from residue_matched import ResiduePanel, auroc, benchmark_table, blosum62_score, weighted_auroc


def toy(seed=0, residues=40, per_residue=8, ties=True):
    """A table in which position carries most of the signal and ties are common."""
    rng = np.random.default_rng(seed)
    position = np.repeat(np.arange(residues), per_residue)
    site = rng.normal(size=residues)[position]
    own = rng.normal(size=len(position))
    score = site + 0.4 * own
    if ties:
        score = np.round(score, 1)
    effect = site + 0.6 * own + rng.normal(scale=0.5, size=len(position))
    altered = effect > 0.6
    reference = effect < 0.0
    return position, score, altered, reference


def brute_auroc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return ((x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])).mean()


def test_auroc_matches_all_pairs():
    rng = np.random.default_rng(1)
    x, y = rng.integers(0, 6, 37), rng.integers(0, 6, 53)
    assert auroc(x, y) == pytest.approx(brute_auroc(x, y))
    assert auroc(x, y) + auroc(y, x) == pytest.approx(1.0)


def test_weighted_auroc_reduces_to_auroc():
    rng = np.random.default_rng(2)
    s = np.round(rng.normal(size=80), 1)
    a = rng.random(80) < 0.3
    assert weighted_auroc(s, a.astype(float), (~a).astype(float)) == pytest.approx(brute_auroc(s[a], s[~a]))


def test_ladder_matches_brute_force():
    position, score, a, b = toy()
    panel = ResiduePanel(position, draws=200, seed=3)
    ladder = panel.ladder(score, a, b)
    assert ladder["across"].estimate == pytest.approx(brute_auroc(score[a], score[b]))
    both = [(a & (position == r)).any() and (b & (position == r)).any() for r in position]
    elig = np.array(both)
    assert ladder["altered_fixed"].estimate == pytest.approx(brute_auroc(score[a & elig], score[b]))
    assert ladder["eligible"].estimate == pytest.approx(brute_auroc(score[a & elig], score[b & elig]))
    num = den = 0.0
    pairs = 0
    for r in np.unique(position):
        x, y = score[a & (position == r)], score[b & (position == r)]
        if len(x) and len(y):
            w = len(x) * len(y) / (len(x) + len(y) + 1)
            num += w * brute_auroc(x, y)
            den += w
            pairs += len(x) * len(y)
    assert ladder["within"].estimate == pytest.approx(num / den)
    assert ladder["within"].counts["pairs"] == pairs
    assert ladder["control_swap"].estimate == pytest.approx(ladder["eligible"].estimate - ladder["altered_fixed"].estimate)


def test_expected_equals_mean_of_shuffles():
    position, score, a, b = toy(seed=5)
    panel = ResiduePanel(position, draws=50, seed=1)
    exact = panel.expected(score, a, b).estimate
    sh = panel.shuffle(score, a, b, draws=20000, seed=4)
    assert sh["pooled"]["null_mean"] == pytest.approx(exact, abs=5e-4)
    assert sh["within"]["null_mean"] == pytest.approx(0.5, abs=5e-3)
    assert sh["pooled"]["observed"] == pytest.approx(panel.across(score, a, b).estimate)
    assert sh["within"]["observed"] == pytest.approx(panel.within(score, a, b).estimate)


def test_shuffle_against_explicit_permutations():
    position, score, a, b = toy(seed=6, residues=12, per_residue=6)
    panel = ResiduePanel(position, draws=10, seed=1)
    rng = np.random.default_rng(9)
    use = a | b
    values = []
    for _ in range(3000):
        lab = a.copy()
        for r in np.unique(position):
            m = np.flatnonzero(use & (position == r))
            lab[m] = rng.permutation(a[m])
        values.append(brute_auroc(score[lab & use], score[~lab & use]))
    sh = panel.shuffle(score, a, b, draws=20000, seed=2)
    assert np.mean(values) == pytest.approx(sh["pooled"]["null_mean"], abs=2e-3)
    assert np.percentile(values, 97.5) == pytest.approx(sh["pooled"]["upper"], abs=6e-3)


def test_position_only_score_has_no_signal_within_residues():
    position, _, a, b = toy(seed=7)
    site_score = np.random.default_rng(0).normal(size=position.max() + 1)[position]
    panel = ResiduePanel(position, draws=100, seed=1)
    ladder = panel.ladder(site_score, a, b)
    assert ladder["within"].estimate == pytest.approx(0.5)
    assert ladder["across"].estimate == pytest.approx(ladder["expected"].estimate)


def test_monotone_transform_and_class_swap():
    position, score, a, b = toy(seed=8)
    panel = ResiduePanel(position, draws=300, seed=2)
    one = panel.ladder(score, a, b)
    two = panel.ladder(np.exp(score), a, b)
    for key in ("across", "altered_fixed", "eligible", "within", "expected"):
        assert one[key].estimate == pytest.approx(two[key].estimate)
        assert one[key].lower == pytest.approx(two[key].lower)
    swapped = panel.ladder(score, b, a)
    assert swapped["across"].estimate == pytest.approx(1 - one["across"].estimate)
    assert swapped["within"].estimate == pytest.approx(1 - one["within"].estimate)


def test_bootstrap_matches_explicit_resampling():
    position, score, a, b = toy(seed=10, residues=25)
    panel = ResiduePanel(position, draws=40, seed=11)
    across = panel.across(score, a, b)
    within = panel.within(score, a, b)
    expected = panel.expected(score, a, b)
    residues = np.unique(position)
    elig = panel.eligible(score, a, b)
    for d in range(5):
        idx = np.concatenate([np.repeat(np.flatnonzero(position == r), int(m))
                              for r, m in zip(residues, panel.M[d])])
        assert across.draws[d] == pytest.approx(brute_auroc(score[idx][a[idx]], score[idx][b[idx]]))
        num = den = 0.0
        for r, m in zip(residues, panel.M[d]):
            x, y = score[a & (position == r)], score[b & (position == r)]
            if m and len(x) and len(y):
                w = len(x) * len(y) / (len(x) + len(y) + 1)
                num += m * w * brute_auroc(x, y)
                den += m * w
        assert within.draws[d] == pytest.approx(num / den)
        # the expectation of the resampled table, with every copy of a residue shuffled on its own
        copy = np.concatenate([np.tile(np.arange(int(m)), (position == r).sum()) + 1000 * k
                               for k, (r, m) in enumerate(zip(residues, panel.M[d]))])
        sub = ResiduePanel(copy, draws=2, seed=0)
        assert expected.draws[d] == pytest.approx(sub.expected(score[idx], a[idx], b[idx]).estimate)
    assert elig.sum() > 0
    assert across.lower <= across.estimate <= across.upper


def test_missing_scores_are_left_out():
    position, score, a, b = toy(seed=12)
    gap = score.copy()
    gap[::7] = np.nan
    panel = ResiduePanel(position, draws=50, seed=1)
    keep = ~np.isnan(gap)
    sub = ResiduePanel(position[keep], draws=50, seed=1)
    assert panel.across(gap, a, b).estimate == pytest.approx(sub.across(score[keep], a[keep], b[keep]).estimate)
    assert panel.within(gap, a, b).estimate == pytest.approx(sub.within(score[keep], a[keep], b[keep]).estimate)


def test_concordance():
    position = np.array([1, 1, 1, 2, 2])
    value = np.array([1.2, 1.5, 2.0, 0.4, 0.9])
    score = np.array([0.1, 0.3, 0.2, 0.9, 0.5])
    panel = ResiduePanel(position, draws=20, seed=0)
    up = panel.concordance(score, value, lower=1.0, direction=1)
    assert up.counts == {"residues": 1, "pairs": 3}
    assert up.estimate == pytest.approx(2 / 3)
    down = panel.concordance(score, value, upper=1.0, direction=-1)
    assert down.estimate == pytest.approx(1.0)
    wide = panel.concordance(score, value, lower=1.0, direction=1, gap=(0.4, np.inf))
    assert wide.counts["pairs"] == 2


def test_blosum62():
    s = blosum62_score(list("AWCLX"), list("AWWIA"))
    assert s[0] == -4 and s[1] == -11 and s[2] == 2 and s[3] == -2 and np.isnan(s[4])
    aa = "ARNDCQEGHILKMFPSTWYV"
    m = np.array([[blosum62_score([a], [b])[0] for b in aa] for a in aa])
    assert np.allclose(m, m.T)
    bio = pytest.importorskip("Bio.Align")
    ref = bio.substitution_matrices.load("BLOSUM62")
    assert all(m[i, j] == -ref[a][b] for i, a in enumerate(aa) for j, b in enumerate(aa))


def test_benchmark_table():
    position, score, a, b = toy(seed=13)
    rng = np.random.default_rng(0)
    letters = np.array(list("ARNDCQEGHILKMFPSTWYV"))
    frame = pd.DataFrame({"position": position, "score": score, "noise": rng.normal(size=len(score)),
                          "altered": a, "reference": b, "wt": letters[position % 20],
                          "mt": letters[(position + 1 + np.arange(len(position)) % 19) % 20]})
    out = benchmark_table(frame, position="position", scores=["score", "noise"], altered="altered",
                          reference="reference", wild_type="wt", mutant="mt", draws=200, seed=1, shuffles=500)
    assert list(out["score"]) == ["score", "noise", "BLOSUM62"]
    assert out.loc[0, "across"] > out.loc[1, "across"]
    assert {"within_minus_baseline", "shuffle_within_p", "same_residue_pair_share"} <= set(out.columns)


KCNQ4 = Path(os.environ.get(
    "RESIDUE_MATCHED_KCNQ4",
    Path(__file__).resolve().parents[1] / "paper" / "supplement" / "Table_S2_kcnq4_assay_variants.csv"))


@pytest.mark.skipif(not KCNQ4.exists(), reason="the KCNQ4 table of the manuscript is not available")
def test_reproduces_the_kcnq4_values_of_the_manuscript():
    q4 = pd.read_csv(KCNQ4)
    panel = ResiduePanel(q4["position"], draws=5000, seed=20261223, all_positions=np.arange(1, 696))
    normal = (q4["assay_class"] == "normal").to_numpy()
    enhanced = (q4["assay_class"] == "current_enhanced").to_numpy()
    reduced = (q4["assay_class"] == "current_reduced").to_numpy()
    am = q4["alphamissense"].to_numpy(float)
    e = panel.ladder(am, enhanced, normal)
    assert [round(e[k].estimate, 3) for k in ("across", "altered_fixed", "eligible", "within", "expected")] == [
        0.845, 0.830, 0.511, 0.423, 0.835]
    assert e["within"].counts == {"residues": 27, "pairs": 111, "n_altered": 35, "n_reference": 87}
    assert e["eligible"].lower == pytest.approx(0.403, abs=0.012) and e["eligible"].upper == pytest.approx(0.614, abs=0.012)
    assert e["within"].lower == pytest.approx(0.303, abs=0.012) and e["within"].upper == pytest.approx(0.545, abs=0.012)
    r = panel.ladder(am, reduced, normal)
    assert [round(r[k].estimate, 3) for k in ("across", "altered_fixed", "eligible", "within", "expected")] == [
        0.848, 0.818, 0.751, 0.717, 0.793]
    assert r["within"].counts["residues"] == 305
    sh = panel.shuffle(am, enhanced, normal, draws=20000, seed=1)
    assert sh["pooled"]["lower"] == pytest.approx(0.809, abs=0.004) and sh["pooled"]["upper"] == pytest.approx(0.861, abs=0.004)
    assert sh["residues_where_labels_move"] == 27
