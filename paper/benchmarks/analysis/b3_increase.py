#!/usr/bin/env python3
"""Increases and decreases in two proteins outside the potassium channel assays.

    python3 -I b3_increase.py /path/to/proteingym

Both data sets are distributed with ProteinGym v1.3 together with the scores of 95
zero-shot models, so no further retrieval is needed.

CARD11 (Meitlis et al. 2020, Am J Hum Genet 107:1029). Saturation genome editing of
residues 4 to 146 with two selections of the same library: growth, which removes loss
of function, and growth under ibrutinib, which enriches gain of function. ProteinGym
labels a substitution fit in each selection (score above -0.4635 and above 0.14475).
    gain       fit under ibrutinib and fit in the growth selection
    loss       unfit in the growth selection and unfit under ibrutinib
    reference  fit in the growth selection and unfit under ibrutinib

Glucokinase (Gersing et al. 2023, Genome Biol 24:97). Yeast complementation scores
rescaled so that synonymous variants centre on one and nonsense variants on zero. The
authors report 0.66 as the boundary for reduced activity and 1.18 for hyperactivity.
    high       score above 1.18
    low        score below 0.66
    reference  score from 0.66 to 1.18

Every model score is oriented as in ProteinGym (higher means fitter); the damage
score is its negative. Intervals are residue bootstrap percentiles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE.parents[1]))
from residue_matched import ResiduePanel, blosum62_score  # noqa: E402

SEED = 20261223
DRAWS = 2000
STEPS = ["across", "altered_fixed", "eligible", "within", "expected",
         "control_swap", "within_minus_across", "across_minus_expected"]
NAMED = ["ESM1b", "TranceptEVE_L", "GEMME", "VenusREM", "BLOSUM62"]


def load(folder: Path, name: str, models: list[str]) -> pd.DataFrame:
    d = pd.read_csv(folder / "zero_shot" / f"{name}.csv", usecols=["mutant", "DMS_score", "DMS_score_bin"] + models)
    d = d[~d["mutant"].str.contains(":")].reset_index(drop=True)
    d["position"] = d["mutant"].str[1:-1].astype(int)
    return d


def run(frame: pd.DataFrame, models: list[str], classes: dict, reference: np.ndarray, label: str, rows: list) -> dict:
    panel = ResiduePanel(frame["position"].to_numpy(), draws=DRAWS, seed=SEED)
    scores = {m: -frame[m].to_numpy(float) for m in models}
    scores["BLOSUM62"] = blosum62_score(frame["mutant"].str[0].to_numpy(), frame["mutant"].str[-1].to_numpy())
    out = {"substitutions": int(len(frame)), "residues": int(frame["position"].nunique()),
           "reference": int(reference.sum())}
    for cname, mask in classes.items():
        ladders = {m: panel.ladder(s, mask, reference) for m, s in scores.items()}
        base = ladders["BLOSUM62"]
        for m, ladder in ladders.items():
            row = {"protein": label, "class": cname, "score": m}
            for step in STEPS:
                row[step], row[step + "_lower"], row[step + "_upper"] = (
                    ladder[step].estimate, ladder[step].lower, ladder[step].upper)
            d = ladder["within"].minus(base["within"])
            row["within_minus_blosum62"], row["within_minus_blosum62_lower"], row["within_minus_blosum62_upper"] = (
                d.estimate, d.lower, d.upper)
            rows.append(row)
        only = [m for m in ladders if m != "BLOSUM62"]
        within = np.array([ladders[m]["within"].estimate for m in only])
        entry = {
            "n": int(mask.sum()), "residues_with_class": int(frame["position"][mask].nunique()),
            "eligible_residues": ladders[only[0]]["within"].counts["residues"],
            "same_residue_pairs": ladders[only[0]]["within"].counts["pairs"],
            "n_at_eligible": ladders[only[0]]["within"].counts["n_altered"],
            "reference_at_eligible": ladders[only[0]]["within"].counts["n_reference"],
            "models": len(only),
        }
        for step in ("across", "altered_fixed", "eligible", "within", "expected"):
            v = np.array([ladders[m][step].estimate for m in only])
            entry[step] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
        entry["within_interval_above_half"] = int(sum(ladders[m]["within"].lower > 0.5 for m in only))
        entry["within_interval_below_half"] = int(sum(ladders[m]["within"].upper < 0.5 for m in only))
        entry["within_interval_includes_half"] = int(sum(
            ladders[m]["within"].lower <= 0.5 <= ladders[m]["within"].upper for m in only))
        entry["across_interval_above_half"] = int(sum(ladders[m]["across"].lower > 0.5 for m in only))
        entry["within_above_blosum62"] = int(sum(
            ladders[m]["within"].minus(base["within"]).lower > 0 for m in only))
        entry["best_across"] = only[int(np.argmax([ladders[m]["across"].estimate for m in only]))]
        entry["best_within"] = only[int(np.argmax(within))]
        for m in NAMED + [entry["best_across"], entry["best_within"]]:
            entry[m] = {step: ladders[m][step].as_dict() for step in STEPS}
            entry[m]["within_minus_blosum62"] = ladders[m]["within"].minus(base["within"]).as_dict()
        out[cname] = entry
        print(label, cname, entry["n"], "eligible residues", entry["eligible_residues"],
              {k: round(entry[k]["median"], 3) for k in ("across", "eligible", "within", "expected")}, flush=True)
    return out, panel, scores


def sweep(panel, scores, value, cuts, reference, extra=None) -> dict:
    """Point estimates for stricter definitions of the high class."""
    out = {}
    only = [m for m in scores if m != "BLOSUM62"]
    for cut in cuts:
        mask = value > cut
        if extra is not None:
            mask &= extra
        across = np.array([panel.across(scores[m], mask, reference).estimate for m in only])
        within = [panel.within(scores[m], mask, reference) for m in only]
        expected = np.array([panel.expected(scores[m], mask, reference).estimate for m in only])
        w = np.array([e.estimate for e in within])
        out[str(cut)] = {
            "n": int(mask.sum()), "eligible_residues": within[0].counts["residues"],
            "same_residue_pairs": within[0].counts["pairs"],
            "across": {"median": float(np.median(across)), "min": float(across.min()), "max": float(across.max())},
            "expected": {"median": float(np.median(expected)), "min": float(expected.min()), "max": float(expected.max())},
            "within": {"median": float(np.median(w)), "min": float(w.min()), "max": float(w.max())},
            "within_interval_above_half": int(sum(e.lower > 0.5 for e in within)),
            "within_interval_below_half": int(sum(e.upper < 0.5 for e in within)),
            "blosum62_within": panel.within(scores["BLOSUM62"], mask, reference).as_dict(),
        }
    return out


def main(folder: Path) -> None:
    models = pd.read_csv(BASE / "results" / "proteingym_models.csv")["model"].tolist()
    rows: list = []
    out = {"settings": {"seed": SEED, "bootstrap_draws": DRAWS, "models": len(models)}}

    gain = load(folder, "CAR11_HUMAN_Meitlis_2020_gof", models)
    loss = load(folder, "CAR11_HUMAN_Meitlis_2020_lof", [])[["mutant", "DMS_score", "DMS_score_bin"]]
    card = gain.merge(loss, on="mutant", suffixes=("", "_growth")).reset_index(drop=True)
    g_fit = card["DMS_score_bin"].to_numpy() == 1
    l_fit = card["DMS_score_bin_growth"].to_numpy() == 1
    reference = ~g_fit & l_fit
    res, panel, scores = run(card, models, {"gain": g_fit & l_fit, "loss": ~g_fit & ~l_fit}, reference, "CARD11", rows)
    res["in_both_selections"] = int(len(card))
    res["gain_label_but_unfit_in_growth"] = int((g_fit & ~l_fit).sum())
    res["positions"] = [int(card["position"].min()), int(card["position"].max())]
    res["sweep_gain"] = sweep(panel, scores, card["DMS_score"].to_numpy(float), [0.14475, 0.4, 0.66, 1.0], reference, l_fit)
    out["CARD11"] = res

    gck = load(folder, "HXK4_HUMAN_Gersing_2022_activity", models)
    x = gck["DMS_score"].to_numpy(float)
    reference = (x >= 0.66) & (x <= 1.18)
    res, panel, scores = run(gck, models, {"high": x > 1.18, "low": x < 0.66}, reference, "Glucokinase", rows)
    res["sweep_high"] = sweep(panel, scores, x, [1.18, 1.5, 2.0], reference)
    out["Glucokinase"] = res

    (BASE / "tables").mkdir(exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(BASE / "tables" / "Table_S22_other_proteins.csv", index=False)
    json.dump(out, open(BASE / "results" / "increase.json", "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
