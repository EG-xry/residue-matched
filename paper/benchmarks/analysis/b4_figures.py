#!/usr/bin/env python3
"""Drawing helpers and panels for Figure 6 (fig6.py arranges the four panels of the paper).

    python3 b4_figures.py

Every plotted value is read from results/ and tables/ in this folder, apart from
the per residue values of Fig. S4, which are recomputed from Table S2 of the
manuscript. The drawing conventions are those of the manuscript's figures
(analysis/a4_figures.py with the colours of analysis/make_figures.py): 6.35 inch
text width, coordinates in points from the upper left, Arial, open axes, panel
letters on navy tabs, teal for lower and gold for higher function. Files are
written only to figures/ in this folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RES, TAB = BASE / "results", BASE / "tables"
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)
SUP = BASE.parent / "supplement"

C = json.loads((RES / "channels.json").read_text())
G = json.loads((RES / "proteingym.json").read_text())
INC = json.loads((RES / "increase.json").read_text())

WIDTH = 6.35 * 72
TABC = "#1B395B"
NAVY, MID, SKY, LIGHT = "#08306B", "#2172B4", "#4292C5", "#9DCAE1"
TEAL, GOLD = "#00B0BF", "#C89A38"
DARK_TEAL, DARK_GOLD = "#0A7A85", "#A38137"
GREY, INK, RULE = "#9AA4AD", "#121C24", "#a5a9ad"
BAND = "#D5DADF"
STROKE = {TEAL: DARK_TEAL, GOLD: DARK_GOLD, SKY: MID, LIGHT: MID, GREY: "#667787", MID: NAVY}
DASH = (0, (3, 2.5))
PRED = ["AlphaMissense", "LoGoFunc", "REVEL", "MutPred2", "ESM-1b", "CADD", "PrimateAI"]

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.6, "xtick.minor.width": 0.5,
    "legend.fontsize": 8, "legend.frameon": False,
    "figure.dpi": 144, "savefig.dpi": 600, "figure.facecolor": "white", "axes.facecolor": "white",
    "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "sans",
    "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
})


# ------------------------------------------------------------------ helpers
def canvas(height):
    return plt.figure(figsize=(WIDTH / 72, height / 72))


def axes(fig, left, top, width, height, **kwargs):
    h = fig.get_figheight() * 72
    return fig.add_axes([left / WIDTH, 1 - (top + height) / h, width / WIDTH, height / h], **kwargs)


def panel(fig, left, top, letter, title):
    width, height = fig.get_size_inches() * 72
    x, y, w, h = left - 1.3, top - 1.7, 14.6, 12.8
    fig.add_artist(FancyBboxPatch((x, height - y - h), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                  transform=mpl.transforms.Affine2D().scale(1 / 72) + fig.dpi_scale_trans,
                                  linewidth=0, facecolor=TABC))
    fig.text((x + w / 2) / width, 1 - (y + h / 2) / height, letter, weight="bold", fontsize=9.1,
             color="white", ha="center", va="center")
    fig.text((left + 17.5) / width, 1 - (top + 8.6) / height, title, color=INK, weight="bold", fontsize=9.5)


def legend(fig, x, y, handles, columns, size=8):
    fig.legend(handles=handles, loc="center", ncol=columns, fontsize=size,
               bbox_to_anchor=(x / WIDTH, 1 - y / (fig.get_figheight() * 72)),
               handlelength=1.4, handletextpad=0.5, columnspacing=1.2, borderpad=0, labelspacing=0.55)


def key(label, colour, shape, filled=True, line=True, size=4):
    return Line2D([], [], color=STROKE.get(colour, colour), marker=shape, lw=1.1, ls="-" if line else "",
                  mfc=colour if filled else "white", mew=0.9, ms=size, label=label)


def interval(ax, est, lo, hi, y, colour, marker, filled=True, size=3.9):
    if lo < ax.get_xlim()[0] or hi > ax.get_xlim()[1]:
        raise ValueError(f"interval {lo}, {hi} exceeds the axis limits {ax.get_xlim()}")
    edge = STROKE.get(colour, colour)
    ax.plot([lo, hi], [y, y], color=edge, lw=1.05, solid_capstyle="round", zorder=2)
    ax.plot(est, y, color=edge, marker=marker, ls="", ms=size, mew=.9, mfc=colour if filled else "white", zorder=3)


def span(ax, values, y, height=.56):
    ax.barh(y, max(values) - min(values), left=min(values), height=height, color=BAND, lw=0, zorder=1)


def rows_axis(ax, labels, xlabel, limits, ticks, reference=.5):
    ax.set(xlim=limits, ylim=(len(labels) - .5, -.5), xlabel=xlabel)
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.axvline(reference, color=INK, lw=.65, ls=DASH, zorder=1)


def save(fig, name):
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if min(bounds.x0, bounds.y0, fig.get_figwidth() - bounds.x1, fig.get_figheight() - bounds.y1) < -0.005:
        raise ValueError(f"{name}: content outside page: {bounds.extents * 72} pt")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print(name, "saved")


def style(direction):
    """Colour and marker of a class: lower function teal circle, higher function gold diamond."""
    return (TEAL, "o") if direction == "lower" else (GOLD, "D")


# ------------------------------------------------------------------ Figure 6
def fig6():
    fig = canvas(458)
    base, ctrl = C["baseline"], C["control_effect"]

    # A. same residue ranking against the substitution matrix
    panel(fig, 3, 3, "A", "Ranking at the same residue")
    rows = [("KCNQ4_near_total", "KCNQ4 near total loss", "lower"), ("KCNQ4_partial", "KCNQ4 partial loss", "lower"),
            ("KCNQ4_enhanced", "KCNQ4 enhanced", "higher"), ("KCNH2_low", "KCNH2 low", "lower"),
            ("KCNH2_high", "KCNH2 high", "higher"), ("KCNQ1_matched_low", "KCNQ1 low", "lower"),
            ("KCNQ1_matched_high", "KCNQ1 high", "higher")]
    ax = axes(fig, 98, 26, 122, 150)
    rows_axis(ax, [r[1] for r in rows], "AUROC within residues", (.2, 1), np.arange(.2, 1.01, .2))
    for i, (k, _, direction) in enumerate(rows):
        colour, marker = style(direction)
        span(ax, [base[k][p]["est"] for p in PRED], i)
        e = base[k]["AlphaMissense"]
        interval(ax, e["est"], e["lo"], e["hi"], i - .17, colour, marker)
        e = base[k]["BLOSUM62"]
        interval(ax, e["est"], e["lo"], e["hi"], i + .17, INK, "s", False, 3.3)
    legend(fig, WIDTH / 2, 222, [key("AlphaMissense, lower function", TEAL, "o"),
                                 key("AlphaMissense, higher function", GOLD, "D"),
                                 key("BLOSUM62", INK, "s", False, size=3.4), Patch(fc=BAND, label="Seven predictors")], 4, 7.8)

    # B. change when the controls come from the same residues
    panel(fig, 235, 3, "B", "Controls moved to the same residues")
    rows = [("KCNQ4_reduced", "KCNQ4 reduced", "lower"), ("KCNQ4_enhanced", "KCNQ4 enhanced", "higher"),
            ("KCNH2_low", "KCNH2 low", "lower"), ("KCNH2_high", "KCNH2 high", "higher"),
            ("KCNQ1_matched_low", "KCNQ1 low", "lower"), ("KCNQ1_matched_high", "KCNQ1 high", "higher")]
    ax = axes(fig, 311, 26, 139, 150)
    rows_axis(ax, [r[1] for r in rows], "Change in AUROC", (-.5, .3), [-.4, -.2, 0, .2], reference=0)
    for i, (k, _, direction) in enumerate(rows):
        colour, marker = style(direction)
        span(ax, [ctrl[k][p]["swap"]["est"] for p in PRED], i)
        e = ctrl[k]["AlphaMissense"]["swap"]
        interval(ax, e["est"], e["lo"], e["hi"], i, colour, marker)

    # C. pairs above and below wild type, without and with matching of the range
    panel(fig, 3, 246, "C", "Pairs above and below wild type")
    nb = C["no_class_boundaries"]
    mm = nb["matched_magnitude"]
    rows = [("KCNQ4 all pairs", nb["KCNQ4"], None), ("KCNQ4 same range", mm["KCNQ4"], "any"),
            ("KCNQ4 larger gaps", mm["KCNQ4"], "above 1.5 fold"),
            ("KCNQ1 all pairs", nb["KCNQ1_extended"], None), ("KCNQ1 same range", mm["KCNQ1 extended"], "any"),
            ("KCNQ1 larger gaps", mm["KCNQ1 extended"], "above 0.25")]
    ax = axes(fig, 98, 269, 122, 128)
    rows_axis(ax, [r[0] for r in rows], "Concordance within residues", (.4, .7), [.4, .5, .6, .7])
    for i, (_, source, gap) in enumerate(rows):
        get = (lambda p, side: source[p][side]) if gap is None else (lambda p, side: source[p][gap][side])
        have = [p for p in PRED if p in source]
        if len(have) > 1:
            for side, off in (("above", -.17), ("below", .17)):
                span(ax, [get(p, side)["est"] for p in have], i + off, height=.26)
        for side, off, direction in (("above", -.17, "higher"), ("below", .17, "lower")):
            colour, marker = style(direction)
            e = get("AlphaMissense", side)
            interval(ax, e["est"], e["lo"], e["hi"], i + off, colour, marker)
    ax.axhline(2.5, color=RULE, lw=.6)
    legend(fig, 112, 444, [key("Both above wild type", GOLD, "D"), key("Both below wild type", TEAL, "o")], 2, 7.8)

    # D. two further proteins, 95 models
    panel(fig, 235, 246, "D", "CARD11 and glucokinase, 95 models")
    t = pd.read_csv(TAB / "Table_S22_other_proteins.csv")
    rows = [("CARD11", "gain", "CARD11 gain", "higher"), ("CARD11", "loss", "CARD11 loss", "lower"),
            ("Glucokinase", "high", "Glucokinase high", "higher"), ("Glucokinase", "low", "Glucokinase low", "lower")]
    ax = axes(fig, 311, 269, 139, 128)
    rows_axis(ax, [r[2] for r in rows], "AUROC", (.3, .9), [.3, .5, .7, .9])
    rng = np.random.default_rng(6)
    for i, (protein, cls, _, direction) in enumerate(rows):
        colour, marker = style(direction)
        part = t[(t.protein == protein) & (t["class"] == cls)]
        models = part[part.score != "BLOSUM62"]
        for column, off, filled in (("across", -.2, False), ("within", .2, True)):
            v = models[column].to_numpy()
            ax.plot(v, i + off + rng.uniform(-.12, .12, len(v)), ls="", marker=marker, ms=2.3, mew=.45,
                    mec=STROKE[colour], mfc=colour if filled else "white", alpha=.8, zorder=2)
            ax.plot([np.median(v)] * 2, [i + off - .19, i + off + .19], color=INK, lw=1.1, zorder=4)
        b62 = part[part.score == "BLOSUM62"].iloc[0]
        ax.plot(b62["within"], i + .2, ls="", marker="s", ms=3.6, mew=.9, mec=INK, mfc="white", zorder=5)
    legend(fig, 345, 444, [key("Across the protein", GREY, "o", False, False, 3.4),
                           key("Within residues", GREY, "o", True, False, 3.4),
                           Line2D([], [], color=INK, lw=1.1, label="Median")], 3, 7.8)
    save(fig, "Fig6")


# ------------------------------------------------------------------ Figure 7
def fig7():
    fig = canvas(424)
    assays = pd.read_csv(RES / "proteingym_assays.csv")
    assays = assays[assays.eligible_residues >= G["rule"]["min_eligible_residues"]]
    models = pd.read_csv(TAB / "Table_S20_proteingym_models.csv")
    scored = models[~models.model.isin(["BLOSUM62", "Assay_residue_mean"])]
    blosum = models[models.model == "BLOSUM62"].iloc[0]
    esm = models[models.model == "ESM1b"].iloc[0]
    rsalor = models[models.model == "RSALOR"].iloc[0]
    rest = scored[~scored.model.isin(["ESM1b", "RSALOR"])]

    # A. share of pairs that compare two substitutions at one residue
    panel(fig, 3, 3, "A", "Pairs that share a residue")
    ax = axes(fig, 40, 28, 172, 128)
    share = assays.same_residue_pair_share * 100
    ax.hist(share, bins=np.logspace(-2, 1, 25), color=LIGHT, edgecolor="white", lw=.5)
    ax.axvline(share.median(), color=INK, lw=.9, ls=DASH)
    ax.set_xscale("log")
    assert share.between(.01, 10).all()
    ax.set(xlim=(.01, 10), xlabel="Pairs at the same residue (% of all pairs)", ylabel="Assays")
    ax.set_xticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
    legend(fig, 126, 192, [Line2D([], [], color=INK, lw=.9, ls=DASH, label="Median")], 1)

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

    # B. what position alone gives
    panel(fig, 235, 3, "B", "Position alone")
    ax = axes(fig, 276, 28, 128, 128)
    scatter(ax, "auc_expected", "AUROC expected from position")
    legend(fig, 340, 192, keys, 4, 7.6)

    # C. ranking inside residues
    panel(fig, 3, 222, "C", "Within residues")
    ax = axes(fig, 40, 247, 128, 128)
    ax.axhline(blosum.auc_within, color=INK, lw=.6, ls=(0, (1, 2)), zorder=1)
    scatter(ax, "auc_within", "AUROC within residues")
    legend(fig, 104, 411, keys, 4, 7.6)

    # D. the best model against the residue mean of the assay itself
    panel(fig, 235, 222, "D", "Best model against the residue alone")
    best = G["focus_models"][0]
    scores = pd.read_csv(RES / "proteingym_assay_model.csv")
    scores = scores[scores.DMS_id.isin(assays.DMS_id)]
    x = scores[scores.model == "Assay_residue_mean"].set_index("DMS_id").auc_all
    y = scores[scores.model == best].set_index("DMS_id").auc_all.reindex(x.index)
    ax = axes(fig, 276, 247, 128, 128)
    ax.plot([.4, 1], [.4, 1], color=INK, lw=.65, ls=DASH, zorder=1)
    ax.plot(x, y, ls="", marker="o", ms=2.8, mew=.45, mec=NAVY, mfc=SKY, alpha=.8, zorder=2)
    ax.set(xlim=(.4, 1), ylim=(.4, 1), xlabel="AUROC, mean of the other substitutions\nat the residue",
           ylabel=f"AUROC, {models[models.model == best].name.iloc[0]}")
    ax.set_xticks([.4, .6, .8, 1])
    ax.set_yticks([.4, .6, .8, 1])
    save(fig, "Fig7")
    return {"assays": int(len(assays)), "below_diagonal": int((y < x).sum()), "best": best}


# --------------------------------------------------------- Supplementary S4
def figs4():
    fig = canvas(250)
    nb = C["no_class_boundaries"]

    # A. boundary for enhanced current
    panel(fig, 3, 3, "A", "Choice of boundary")
    sweep = nb["boundary_sweep"]
    cuts = sorted(sweep, key=float)
    x = np.arange(len(cuts))
    ax = axes(fig, 36, 28, 108, 140)
    within = np.array([[sweep[c][p]["within"]["est"] for p in PRED] for c in cuts])
    ax.fill_between(x, within.min(1), within.max(1), color=BAND, lw=0, zorder=1)
    ax.axhline(.5, color=INK, lw=.65, ls=DASH, zorder=1)
    am = [sweep[c]["AlphaMissense"]["within"] for c in cuts]
    ax.plot(x, [sweep[c]["AlphaMissense"]["pooled"]["est"] for c in cuts], color=NAVY, lw=1, marker="o", ms=3.6,
            mfc="white", mew=.9, zorder=3)
    for i, e in enumerate(am):
        ax.plot([i, i], [e["lo"], e["hi"]], color=DARK_GOLD, lw=1.05, solid_capstyle="round", zorder=2)
    ax.plot(x, [e["est"] for e in am], color=DARK_GOLD, lw=1, marker="D", ms=3.8, mfc=GOLD, mew=.9, zorder=4)
    ax.set(xlim=(-.4, len(cuts) - .6), ylim=(.2, 1), xlabel="Boundary (multiple of wild type)", ylabel="AUROC vs normal")
    ax.set_xticks(x, [c.rstrip("0").rstrip(".") if "." in c else c for c in cuts], fontsize=7.4)
    ax.set_yticks(np.arange(.2, 1.01, .2))
    legend(fig, 78, 218, [key("Across the protein", NAVY, "o", False), key("Within residues", GOLD, "D"),
                          Patch(fc=BAND, label="Seven predictors, within")], 1, 7.6)

    # B. per residue ranking against the score of the residue
    panel(fig, 158, 3, "B", "Score of the residue")
    q4 = pd.read_csv(SUP / "Table_S2_kcnq4_assay_variants.csv")
    enhanced, normal = q4.assay_class == "current_enhanced", q4.assay_class == "normal"
    site_mean = q4.groupby("position").alphamissense.mean()
    pts = []
    for pos, g in q4[(enhanced | normal) & q4.alphamissense.notna()].groupby("position"):
        a = g.loc[g.assay_class == "current_enhanced", "alphamissense"].to_numpy()
        b = g.loc[g.assay_class == "normal", "alphamissense"].to_numpy()
        if len(a) and len(b):
            auc = ((a[:, None] > b[None, :]) + .5 * (a[:, None] == b[None, :])).mean()
            pts.append((site_mean[pos], auc, len(a) * len(b) / (len(a) + len(b) + 1)))
    pts = np.array(pts)
    assert len(pts) == C["inverse_signal"]["trend"]["residues"]
    ax = axes(fig, 190, 28, 108, 140)
    ax.axhline(.5, color=INK, lw=.65, ls=DASH, zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], s=9 + 26 * pts[:, 2], fc=GOLD, ec=DARK_GOLD, lw=.7, alpha=.85, zorder=3)
    ax.set(xlim=(.2, 1.03), ylim=(-.05, 1.05), xlabel="Mean AlphaMissense score of the residue",
           ylabel="AUROC at the residue")
    ax.set_xticks([.2, .4, .6, .8, 1])
    ax.set_yticks([0, .25, .5, .75, 1])
    legend(fig, 244, 212, [Line2D([], [], ls="", marker="o", ms=4.5, mfc=GOLD, mec=DARK_GOLD, mew=.7,
                                  label="Residue, area by weight")], 1, 7.6)

    # C. where high KCNQ1 function was observed
    panel(fig, 312, 3, "C", "High KCNQ1 function")
    q1 = pd.read_csv(SUP / "Table_S9a_kcnq1.csv", low_memory=False)
    q1 = q1[q1.q1_alphamissense.notna()]
    counts = q1[q1.q1_assay_class == "high"].groupby("q1_position").size()
    assert int(counts.sum()) == C["high_classes"]["KCNQ1"]["high"]
    ax = axes(fig, 344, 28, 108, 140)
    motif = (counts.index >= 659) & (counts.index <= 665)
    ax.bar(counts.index[~motif], counts[~motif], width=2.2, color=GREY, lw=0)
    ax.bar(counts.index[motif], counts[motif], width=2.2, color=GOLD, lw=0)
    ax.set(xlim=(0, 680), ylim=(0, 20), xlabel="KCNQ1 residue", ylabel="High function substitutions")
    ax.set_xticks([0, 200, 400, 600])
    ax.set_yticks([0, 5, 10, 15, 20])
    legend(fig, 398, 212, [Patch(fc=GOLD, label="Residues 659 to 665"), Patch(fc=GREY, label="Other residues")], 1, 7.6)
    save(fig, "FigS4")
    return {"residues": int(len(pts))}


# --------------------------------------------------------- Supplementary S5
def figs5():
    fig = canvas(250)
    models = pd.read_csv(TAB / "Table_S20_proteingym_models.csv")
    scored = models[~models.model.isin(["BLOSUM62", "Assay_residue_mean"])]

    # A. order of the models under the two control choices
    panel(fig, 3, 3, "A", "Order of the 95 models")
    ax = axes(fig, 40, 28, 140, 140)
    ax.plot([1, 95], [1, 95], color=INK, lw=.65, ls=DASH, zorder=1)
    ax.plot(scored.rank_auc_all, scored.rank_auc_within, ls="", marker="o", ms=3, mew=.5, mec=NAVY, mfc=SKY,
            alpha=.85, zorder=2)
    ax.set(xlim=(98, -2), ylim=(98, -2), xlabel="Rank across the protein", ylabel="Rank within residues")
    ax.set_xticks([1, 25, 50, 75, 95])
    ax.set_yticks([1, 25, 50, 75, 95])

    # B. the three readings by type of assay
    panel(fig, 205, 3, "B", "Type of assay")
    best = G["focus_models"][0]
    order = ["Stability", "Expression", "Binding", "Activity", "OrganismalFitness"]
    names = {"OrganismalFitness": "Organismal fitness"}
    ax = axes(fig, 296, 28, 152, 140)
    rows_axis(ax, [f"{names.get(s, s)} ({G['splits']['selection:' + s]['assays']})" for s in order], "AUROC",
              (.45, .9), [.5, .6, .7, .8, .9])
    for i, s in enumerate(order):
        e = G["splits"]["selection:" + s]
        for model, off, colour, filled in ((best, -.17, MID, True), ("BLOSUM62", .17, INK, False)):
            v = e[model]
            ax.plot([v["auc_expected"], v["auc_all"]], [i + off] * 2, color=BAND, lw=3.2, solid_capstyle="butt", zorder=1)
            ax.plot(v["auc_all"], i + off, ls="", marker="o", ms=4, mew=.9, mec=STROKE.get(colour, colour),
                    mfc=colour if filled else "white", zorder=3)
            ax.plot(v["auc_expected"], i + off, ls="", marker="|", ms=6, mew=1.1, mec=STROKE.get(colour, colour), zorder=3)
            ax.plot(v["auc_within"], i + off, ls="", marker="D", ms=3.6, mew=.9, mec=STROKE.get(colour, colour),
                    mfc=colour if filled else "white", zorder=4)
    label = models[models.model == best].name.iloc[0]
    legend(fig, 330, 216, [Patch(fc=MID, label=label), Patch(fc="white", ec=INK, lw=.8, label="BLOSUM62"),
                           Line2D([], [], ls="", marker="o", ms=4, mec=INK, mfc="white", mew=.9, label="Across the protein"),
                           Line2D([], [], ls="", marker="|", ms=6, mec=INK, mew=1.1, label="Position alone"),
                           Line2D([], [], ls="", marker="D", ms=3.6, mec=INK, mfc="white", mew=.9, label="Within residues")],
           3, 7.4)
    save(fig, "FigS5")


if __name__ == "__main__":
    fig6()
    notes = {"fig7": fig7(), "figs4": figs4()}
    figs5()
    (OUT / "figure_notes.json").write_text(json.dumps(notes, indent=1))
    print(notes)
