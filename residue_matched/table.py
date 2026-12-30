"""One call benchmark of several scores in a table of substitutions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import ResiduePanel
from .matrix import blosum62_score

BASELINE = "BLOSUM62"
STEPS = ["across", "altered_fixed", "eligible", "within", "expected",
         "control_swap", "within_minus_across", "across_minus_expected"]


def benchmark_table(frame: pd.DataFrame, *, position: str, scores: list[str], altered, reference,
                    wild_type: str | None = None, mutant: str | None = None, draws: int = 5000,
                    seed: int = 0, all_positions=None, shuffles: int = 0) -> pd.DataFrame:
    """Residue matched benchmark of every score column.

    frame       one row per substitution
    position    column with the residue number
    scores      columns with scores, higher meaning a larger predicted effect
    altered     boolean array or column name marking the altered class
    reference   boolean array or column name marking the reference class
    wild_type, mutant
                columns with one letter amino acid codes. When both are given, BLOSUM62
                is added as a baseline and every score is compared with it inside residues.
    shuffles    number of label shuffles inside residues; 0 skips the Monte Carlo ranges

    Returns one row per score with the estimate and 95% interval of every statistic.
    """
    a = frame[altered].to_numpy(bool) if isinstance(altered, str) else np.asarray(altered, bool)
    b = frame[reference].to_numpy(bool) if isinstance(reference, str) else np.asarray(reference, bool)
    panel = ResiduePanel(frame[position].to_numpy(), draws=draws, seed=seed, all_positions=all_positions)
    columns = {name: frame[name].to_numpy(float) for name in scores}
    if wild_type is not None and mutant is not None:
        columns[BASELINE] = blosum62_score(frame[wild_type].to_numpy(), frame[mutant].to_numpy())
    ladders = {name: panel.ladder(values, a, b) for name, values in columns.items()}
    rows = []
    for name, ladder in ladders.items():
        row = {"score": name}
        row.update({"n_altered": ladder["across"].counts["n_altered"],
                    "n_reference": ladder["across"].counts["n_reference"],
                    "eligible_residues": ladder["within"].counts["residues"],
                    "same_residue_pairs": ladder["within"].counts["pairs"]})
        total = row["n_altered"] * row["n_reference"]
        row["same_residue_pair_share"] = row["same_residue_pairs"] / total if total else np.nan
        for step in STEPS:
            est = ladder[step]
            row[step], row[step + "_lower"], row[step + "_upper"] = est.estimate, est.lower, est.upper
        if BASELINE in ladders and name != BASELINE:
            # the baseline is compared on the substitutions this score covers
            base = panel.within(np.where(np.isnan(columns[name]), np.nan, columns[BASELINE]), a, b)
            d = ladder["within"].minus(base)
            row["within_minus_baseline"], row["within_minus_baseline_lower"], row["within_minus_baseline_upper"] = (
                d.estimate, d.lower, d.upper)
        if shuffles:
            sh = panel.shuffle(columns[name], a, b, draws=shuffles, seed=seed)
            row["shuffle_pooled_lower"], row["shuffle_pooled_upper"] = sh["pooled"]["lower"], sh["pooled"]["upper"]
            row["shuffle_within_lower"], row["shuffle_within_upper"] = sh["within"]["lower"], sh["within"]["upper"]
            row["shuffle_within_p"] = sh["within"]["p_two_sided"]
        rows.append(row)
    return pd.DataFrame(rows)
