#!/usr/bin/env python3
"""Figure 6 of the paper.

    python3 fig6.py

(A) CARD11 and glucokinase, 95 models; (B, C) ProteinGym; (D) the three potassium channel
assays within residues, AlphaMissense against BLOSUM62. Drawing helpers, palette and data
come from b4_figures.py and the result files beside it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
PREV = HERE.parent
sys.path.insert(0, str(PREV / "analysis"))
sys.dont_write_bytecode = True
import b4_figures as F  # noqa: E402

F.OUT = HERE.parents[1] / "figures"
F.OUT.mkdir(exist_ok=True)
C, G = F.C, F.G
TEAL, GOLD, INK, NAVY, SKY, GREY, BAND, DASH, WIDTH = F.TEAL, F.GOLD, F.INK, F.NAVY, F.SKY, F.GREY, F.BAND, F.DASH, F.WIDTH


def fig6():
    fig = F.canvas(500)

    # A. two further proteins, 95 models
    F.panel(fig, 3, 3, "A", "CARD11 and glucokinase, 95 models")
    t = pd.read_csv(PREV / "tables" / "Table_S22_other_proteins.csv")
    rows = [("CARD11", "gain", "CARD11 gain", "higher"), ("CARD11", "loss", "CARD11 loss", "lower"),
            ("Glucokinase", "high", "Glucokinase high", "higher"), ("Glucokinase", "low", "Glucokinase low", "lower")]
    ax = F.axes(fig, 84, 28, 134, 150)
    F.rows_axis(ax, [r[2] for r in rows], "AUROC", (.3, .9), [.3, .5, .7, .9])
    rng = np.random.default_rng(6)
    for i, (protein, cls, _, direction) in enumerate(rows):
        colour, marker = F.style(direction)
        part = t[(t.protein == protein) & (t["class"] == cls)]
        models = part[part.score != "BLOSUM62"]
        assert len(models) == 95
        for column, off, filled in (("across", -.2, False), ("within", .2, True)):
            v = models[column].to_numpy()
            ax.plot(v, i + off + rng.uniform(-.12, .12, len(v)), ls="", marker=marker, ms=2.3, mew=.45,
                    mec=F.STROKE[colour], mfc=colour if filled else "white", alpha=.8, zorder=2)
            ax.plot([np.median(v)] * 2, [i + off - .19, i + off + .19], color=INK, lw=1.1, zorder=4)
        b62 = part[part.score == "BLOSUM62"].iloc[0]
        ax.plot(b62["within"], i + .2, ls="", marker="s", ms=3.6, mew=.9, mec=INK, mfc="white", zorder=5)
    F.legend(fig, 112, 222, [F.key("Across the protein", GREY, "o", False, False, 3.4),
                             F.key("Within residues", GREY, "o", True, False, 3.4),
                             Line2D([], [], color=INK, lw=1.1, label="Median"),
                             F.key("BLOSUM62", INK, "s", False, False, 3.4)], 2, 7.8)

    # D. the three channel assays within residues, against the substitution matrix
    F.panel(fig, 235, 262, "D", "Potassium channels, within residues")
    base = C["baseline"]
    rows = [("KCNQ4_near_total", "KCNQ4 near total loss", "lower"), ("KCNQ4_partial", "KCNQ4 partial loss", "lower"),
            ("KCNQ4_enhanced", "KCNQ4 enhanced", "higher"), ("KCNH2_low", "KCNH2 low", "lower"),
            ("KCNH2_high", "KCNH2 high", "higher"), ("KCNQ1_matched_low", "KCNQ1 low", "lower"),
            ("KCNQ1_matched_high", "KCNQ1 high", "higher")]
    ax = F.axes(fig, 330, 287, 120, 150)
    F.rows_axis(ax, [r[1] for r in rows], "AUROC within residues", (.2, 1), np.arange(.2, 1.01, .2))
    for i, (k, _, direction) in enumerate(rows):
        colour, marker = F.style(direction)
        F.span(ax, [base[k][p]["est"] for p in F.PRED], i)
        e = base[k]["AlphaMissense"]
        F.interval(ax, e["est"], e["lo"], e["hi"], i - .17, colour, marker)
        e = base[k]["BLOSUM62"]
        F.interval(ax, e["est"], e["lo"], e["hi"], i + .17, INK, "s", False, 3.3)
    F.legend(fig, 345, 481, [F.key("AlphaMissense, lower", TEAL, "o"), F.key("AlphaMissense, higher", GOLD, "D"),
                             F.key("BLOSUM62", INK, "s", False, size=3.4), Patch(fc=BAND, label="Seven predictors")], 2, 7.8)

    # C and D. ProteinGym: position alone, and within residues, against the pooled value
    models = pd.read_csv(PREV / "tables" / "Table_S20_proteingym_models.csv")
    scored = models[~models.model.isin(["BLOSUM62", "Assay_residue_mean"])]
    blosum = models[models.model == "BLOSUM62"].iloc[0]
    esm = models[models.model == "ESM1b"].iloc[0]
    rsalor = models[models.model == "RSALOR"].iloc[0]
    rest = scored[~scored.model.isin(["ESM1b", "RSALOR"])]
    assert len(scored) == 95

    def scatter(ax, column, ylabel):
        ax.plot([.5, .82], [.5, .82], color=INK, lw=.65, ls=DASH, zorder=1)
        ax.plot(rest.auc_all, rest[column], ls="", marker="o", ms=3, mew=.5, mec=NAVY, mfc=SKY, alpha=.85, zorder=2)
        ax.plot(esm.auc_all, esm[column], ls="", marker="s", ms=4.2, mew=.8, mec=INK, mfc=GOLD, zorder=4)
        ax.plot(rsalor.auc_all, rsalor[column], ls="", marker="^", ms=4.6, mew=.8, mec=INK, mfc=TEAL, zorder=4)
        ax.plot(blosum.auc_all, blosum[column], ls="", marker="D", ms=4, mew=.9, mec=INK, mfc="white", zorder=4)
        ax.set(xlim=(.5, .82), ylim=(.5, .82), xlabel="AUROC across the protein", ylabel=ylabel)
        ax.set_xticks([.5, .6, .7, .8])
        ax.set_yticks([.5, .6, .7, .8])

    keys = [Line2D([], [], ls="", marker="o", ms=3.2, mew=.5, mec=NAVY, mfc=SKY, label="Model"),
            Line2D([], [], ls="", marker="s", ms=4.2, mew=.8, mec=INK, mfc=GOLD, label="ESM-1b"),
            Line2D([], [], ls="", marker="^", ms=4.6, mew=.8, mec=INK, mfc=TEAL, label="RSALOR"),
            Line2D([], [], ls="", marker="D", ms=4, mew=.9, mec=INK, mfc="white", label="BLOSUM62")]
    F.panel(fig, 235, 3, "B", "ProteinGym, position alone")
    ax = F.axes(fig, 290, 28, 150, 150)
    scatter(ax, "auc_expected", "AUROC expected from position")
    F.legend(fig, 345, 222, keys, 2, 7.8)
    F.panel(fig, 3, 262, "C", "ProteinGym, within residues")
    ax = F.axes(fig, 58, 287, 150, 150)
    ax.axhline(blosum.auc_within, color=INK, lw=.6, ls=(0, (1, 2)), zorder=1)
    scatter(ax, "auc_within", "AUROC within residues")
    F.legend(fig, 112, 481, keys, 2, 7.8)
    F.save(fig, "Fig6")


if __name__ == "__main__":
    fig6()
