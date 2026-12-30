"""Render the main and supplementary figures from the saved analysis results.

The drawing area is the manuscript's 6.35 inch text width. Panel coordinates
are in printer's points, measured from the upper left of the figure. Axes are
open, and make_figures.py sets the final colours. PDFs
embed TrueType fonts. The PNGs for Word are rendered at 600 dpi.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)
K = json.loads((RES / "kcnq4_numbers.json").read_text())
F = json.loads((RES / "kcnq4_followup.json").read_text())
P = json.loads((RES / "panel_numbers.json").read_text())
BY_GENE = P["cohort"]["by_gene"]
GENES = sorted(BY_GENE, key=lambda g: (not BY_GENE[g]["gof"], bool(BY_GENE[g]["lof"]),
                                        -BY_GENE[g]["n"]))
MIXED = [g for g in GENES if BY_GENE[g]["gof"] and BY_GENE[g]["lof"]]
PREDICTORS = ["AlphaMissense", "ESM-1b", "REVEL", "CADD", "MutPred2", "PrimateAI", "LoGoFunc"]
ALL = K["auroc"]["all"]
ORDER = sorted(PREDICTORS, key=lambda n: -ALL[n]["current_reduced_vs_normal"]["auroc"])
WIDTH = 6.35 * 72
GAIN, LOSS, NORMAL = "#e6550d", "#3182bd", "#9aa0a6"
INTERFACE, ALPHA, FOLD = "#54278f", "#d01c8b", "#2166ac"
INK, RULE = "#202124", "#a5a9ad"
DASH = (0, (3, 2.5))
CLASSES = [
    ("current_reduced", "Reduced current", LOSS, "o", True),
    ("gating_right", "Rightward shift", LOSS, "o", False),
    ("current_enhanced", "Enhanced current", GAIN, "D", True),
    ("gating_left", "Leftward shift", GAIN, "D", False),
]
CALLS = [("gof", "GoF", GAIN), ("lof", "LoF", LOSS), ("neutral", "Neutral", NORMAL)]
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "legend.fontsize": 8, "legend.frameon": False,
    "figure.dpi": 144, "savefig.dpi": 600, "figure.facecolor": "white", "axes.facecolor": "white",
    "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "sans",
    "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
})


def canvas(height):
    return plt.figure(figsize=(WIDTH / 72, height / 72))


def axes(fig, left, top, width, height, **kwargs):
    h = fig.get_figheight() * 72
    return fig.add_axes([left / WIDTH, 1 - (top + height) / h, width / WIDTH, height / h], **kwargs)


def panel(fig, left, top, letter, title):
    y = 1 - (top + 10) / (fig.get_figheight() * 72)
    fig.text(left / WIDTH, y, letter, weight="bold", fontsize=11)
    fig.text((left + 15) / WIDTH, y, title, fontsize=9.5, weight="bold")


def legend(fig, x, y, handles, columns, size=8):
    fig.legend(handles=handles, loc="center", ncol=columns, fontsize=size,
               bbox_to_anchor=(x / WIDTH, 1 - y / (fig.get_figheight() * 72)),
               handlelength=1.4, handletextpad=0.5, columnspacing=1.2, borderpad=0, labelspacing=0.55)


def key(label, colour, shape, filled=True, line=True):
    return Line2D([], [], color=colour, marker=shape, lw=1.1, ls="-" if line else "",
                  mfc=colour if filled else "white", mew=0.9, ms=4, label=label)


def save(fig, number):
    # Keep the physical page size fixed. Catch cropped labels before export.
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if min(bounds.x0, bounds.y0, fig.get_figwidth() - bounds.x1, fig.get_figheight() - bounds.y1) < -0.005:
        raise ValueError(f"Fig{number}: content outside page: {bounds.extents * 72} pt")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"Fig{number}.{ext}", facecolor="white")
    plt.close(fig)
    print(f"Fig{number} saved")


def call_bars(ax, rows, labels, annotate=False):
    for i, row in enumerate(rows):
        total = sum(row[k] for k, _, _ in CALLS)
        left = 0
        for k, _, colour in CALLS:
            width = row[k] * 100 / total
            if width:
                ax.barh(i, width, left=left, height=0.66, color=colour, edgecolor="white", lw=0.65)
                if annotate:
                    ax.text(left + width / 2, i, f"{width:.0f}", ha="center", va="center",
                            color=INK if colour == NORMAL else "white", weight="bold", fontsize=7.5)
            left += width
    ax.set_yticks(range(len(rows)), labels)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set(xlim=(0, 100), ylim=(len(rows) - 0.5, -0.5), xlabel="Variants (%)")
    ax.set_xticks([0, 25, 50, 75, 100])


def call_key(fig, x, y):
    legend(fig, x, y, [Patch(fc=c, label=label) for _, label, c in CALLS], 3)


def fig1():
    fig = canvas(250)
    panel(fig, 3, 3, "A", "False negative rate by gene")
    panel(fig, 259, 3, "B", "LoGoFunc predictions")
    ax = axes(fig, 63, 26, 183, 164)
    order = sorted(P["fnr_mean"], key=P["fnr_mean"].get)
    values = np.array([[P["fnr"][m][g] for g in GENES] for m in order])
    im = ax.imshow(values, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    for (i, j), val in np.ndenumerate(values):
        rgb = np.array(im.cmap(im.norm(val))[:3])
        lum = np.dot(np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4),
                     [.2126, .7152, .0722])
        ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8.2,
                color="white" if lum < .18 else "#101010")
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks(range(len(GENES)), [f"{g}\n({BY_GENE[g]['n']})" for g in GENES], fontsize=7.4)
    ax.tick_params(length=0, pad=4)
    ax.spines[:].set_visible(False)
    for i in range(1, len(GENES)):
        ax.axvline(i - 0.5, color="white", lw=1.8 if i in [1, 1 + len(MIXED)] else 0.35)
    cb = fig.colorbar(im, cax=axes(fig, 65, 219, 178, 6), orientation="horizontal",
                      ticks=[0, 20, 40, 60, 80, 100])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=2, labelsize=7.5)
    cb.set_label("False negative rate (%)", labelpad=1.4, fontsize=8)
    bx = axes(fig, 331, 26, 115, 164)
    groups = [(g, m) for m in ("GoF", "LoF") for g in GENES if BY_GENE[g][m.lower()]]
    rows = [P["logofunc_calls"][f"{g}_{m}"] for g, m in groups]
    labels = [f"{g} {m} ({sum(r.values())})" for (g, m), r in zip(groups, rows)]
    call_bars(bx, rows, labels)
    bx.axhline(sum(m == "GoF" for _, m in groups) - 0.5, color=INK, lw=0.6, ls=DASH)
    call_key(fig, 361, 235)
    save(fig, "S1")


def box(ax, values, x, colour, width=.58, opacity=.23):
    ax.boxplot(values, positions=[x], widths=width, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=mpl.colors.to_rgba(colour, opacity), edgecolor=colour, lw=.85),
               medianprops=dict(color=INK, lw=1.25, zorder=5),
               whiskerprops=dict(color=colour, lw=.85), capprops=dict(color=colour, lw=.85))


def fig2():
    fig = canvas(270)
    panel(fig, 3, 3, "A", "Difference in false negative rates")
    panel(fig, 225, 3, "B", "Predicted change in stability")
    ax = axes(fig, 64, 26, 145, 182)
    delta = P["delta_error_all"]["per_method"]
    order = sorted(delta, key=delta.get, reverse=True)
    by_gene = P["delta_error_by_gene"]
    yg = np.arange(len(MIXED)) + len(order) + 0.6
    ax.axvline(0, color=INK, lw=.65, zorder=0)
    for i, m in enumerate(order):
        val = delta[m]
        ax.barh(i, val, color=LOSS if val > 0 else GAIN, height=.60)
        ax.text(val + (1.3 if val >= 0 else -1.3), i, format(val, "+.1f").replace("-", "−") if val else "0",
                ha="left" if val >= 0 else "right", va="center", fontsize=7.5)
    for y, g in zip(yg, MIXED):
        v = by_gene[g]
        if min(v["n_gof"], v["n_lof"]) >= 5:
            ax.plot([v["mean_lo"], v["mean_hi"]], [y, y], color=INK, lw=1.1)
        ax.plot(v["mean"], y, marker="D", mfc="white", mec=INK, ms=4.6, mew=.95)
    ax.axhline(len(order) - 0.2, color=RULE, lw=.7, ls=DASH)
    ax.set_yticks(list(range(len(order))) + list(yg), order +
                  [f"{g} ({by_gene[g]['n_gof']}, {by_gene[g]['n_lof']})" for g in MIXED])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set(xlim=(-42, 15), ylim=(yg[-1] + .65, -.6), xlabel="FNR(LoF) − FNR(GoF) (percentage points)")
    ax.set_xticks([-40, -30, -20, -10, 0, 10])
    legend(fig, 116, 253, [Patch(fc=GAIN, label="GoF missed more often"),
                           Patch(fc=LOSS, label="LoF missed more often"),
                           key("Mean within a gene", INK, "D", False, False)], 2, 7.5)

    bx = axes(fig, 254, 26, 199, 182)
    t = pd.read_csv(BASE / "supplement" / "Table_S1_panel_variants.csv")
    rng = np.random.default_rng(1)
    pos, labels, x = [], [], 0.
    for g in GENES:
        gene_pos = []
        for m, c in [("GoF", GAIN), ("LoF", LOSS)]:
            v = t.loc[(t.gene == g) & (t.mechanism_label == m), "premps_ddg_kcal_per_mol"].dropna().values
            if not len(v):
                continue
            box(bx, v, x, c, width=.64)
            bx.scatter(x + rng.uniform(-.21, .21, len(v)), v, s=8, color=c, alpha=.9,
                       edgecolors="white", linewidth=.28, zorder=3)
            pos.append(x)
            gene_pos.append(x)
            labels.append(f"({len(v)})")
            x += 1
        bx.text(np.mean(gene_pos), -0.09, g, transform=bx.get_xaxis_transform(), ha="center",
                va="top", fontsize=7.5)
        x += .68
    bx.axhline(0, color=INK, lw=.55, ls=DASH, zorder=0)
    bx.set_xticks(pos, labels, fontsize=7.5)
    bx.tick_params(axis="x", length=0)
    bx.set(xlim=(-.75, pos[-1] + .75), ylim=(-1.8, 3.8), ylabel="PremPS ΔΔG (kcal/mol)")
    legend(fig, 351, 251, [Patch(fc=GAIN, label="GoF"), Patch(fc=LOSS, label="LoF")], 2)
    save(fig, "S2")


def interval(ax, estimate, y, colour, marker, filled, size=3.9):
    low, high = estimate["lo"], estimate["hi"]
    if low < ax.get_xlim()[0] or high > ax.get_xlim()[1]:
        raise ValueError(f"Interval {low}, {high} exceeds axis limits")
    ax.plot([low, high], [y, y], color=colour, lw=1.05, solid_capstyle="round", zorder=2)
    ax.plot(estimate["auroc"], y, color=colour, marker=marker, ls="", ms=size,
            mew=.9, mfc=colour if filled else "white", zorder=3)


def forest_axis(ax, labels, xlabel, limits=(.2, 1)):
    ax.set(xlim=limits, ylim=(len(labels) - .5, -.5), xlabel=xlabel)
    ax.set_xticks(np.arange(.2, limits[1] + .01, .2))
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.axvline(.5, color=INK, lw=.65, ls=DASH, zorder=1)


def detection(ax, within=False):
    # Same methods, marker order, axis limits and spacing for 3B and 4A.
    data = F["within_residue"]["auroc"] if within else ALL
    forest_axis(ax, ORDER + ["FoldX ΔΔG"], "AUROC vs normal variants")
    for i, method in enumerate(ORDER + ["FoldX"]):
        for off, (group, _, colour, marker, filled) in zip([-.305, -.105, .105, .305], CLASSES):
            name = group.split("_")[1] if within else group
            interval(ax, data[method][name + "_vs_normal"], i + off, colour, marker, filled)
    ax.axhline(len(ORDER) - .5, color=RULE, lw=.6)


def detection_key(fig, x, y):
    legend(fig, x, y, [key(label, c, mk, fill) for _, label, c, mk, fill in CLASSES], 2)


def fig3():
    fig = canvas(305)
    panel(fig, 3, 3, "A", "KCNQ4 current and voltage dependence")
    panel(fig, 235, 3, "B", "Detection across the protein")
    t = pd.read_csv(BASE / "data" / "kcnq4_assay_table.csv")
    ax = axes(fig, 36, 87, 182, 152)
    hist = axes(fig, 36, 26, 182, 51, sharex=ax)
    loss = t.assay_class.isin(["current_reduced", "gating_right"])
    gain = t.assay_class.isin(["current_enhanced", "gating_left"])
    normal = t.assay_class == "normal"
    colours = [NORMAL, LOSS, GAIN]
    masks = [normal, loss, gain]
    bins = np.linspace(-.25, 5.2, 78)
    assert t.current.between(bins[0], bins[-1]).all()
    hist.hist([t.loc[m, "current"] for m in masks], bins=bins, color=colours, stacked=True, lw=0)
    hist.tick_params(axis="x", bottom=False, labelbottom=False)
    hist.set_ylabel("Variants")
    for m, c, size, alpha in zip(masks, colours, [3.5, 6, 7], [.35, .76, .9]):
        v = t[m].dropna(subset=["dv"])
        ax.scatter(v.current, v.dv, s=size, fc=c, alpha=alpha, lw=0, rasterized=True)
    ax.set(xlim=(bins[0], bins[-1]), ylim=(-36, 41), ylabel=r"ΔV$_{1/2}$ (mV)",
           xlabel="Current relative to wild type")
    ax.set_yticks(range(-30, 41, 10))
    legend(fig, 119, 286, [Patch(fc=c, label=lab) for c, lab in
                           [(LOSS, "Loss type"), (GAIN, "Gain type"), (NORMAL, "Normal")]], 3)
    detection(axes(fig, 296, 26, 153, 213))
    detection_key(fig, 351, 286)
    save(fig, 1)


def fig4():
    fig = canvas(305)
    panel(fig, 3, 3, "A", "Detection at the same residue")
    panel(fig, 232, 3, "B", "Current relative to wild type (n)")
    detection(axes(fig, 64, 26, 153, 213), within=True)
    detection_key(fig, 116, 286)
    bins = F["bins"]
    labels = {"below_0.05": "<0.05", "0.05_to_0.25": "0.05 to 0.25", "0.25_to_0.54": "0.25 to 0.545",
              "0.54_to_0.8": "0.545 to 0.80", "1.25_to_1.5": "1.25 to 1.50", "1.5_to_2.08": "1.50 to 2.08",
              "2.08_to_3": "2.08 to 3.00", "3_or_more": "≥3.00"}
    order = bins["order"]
    bx = axes(fig, 304, 26, 145, 213)
    forest_axis(bx, [f"{labels[k]} ({bins['n'][k]})" for k in order], "AUROC vs near wild type")
    for i, group in enumerate(order):
        vals = [bins["auroc"][p][group]["auroc"] for p in PREDICTORS]
        bx.barh(i, max(vals) - min(vals), left=min(vals), height=.69, color="#d5d8db", lw=0, zorder=0)
        interval(bx, bins["auroc"]["AlphaMissense"][group], i - .16, ALPHA, "o", True, size=4.3)
        interval(bx, bins["auroc"]["FoldX"][group], i + .16, FOLD, "s", True, size=4.1)
    for y in [2.5, 5.5]:
        bx.axhline(y, color=RULE, lw=.7, ls=(0, (1.5, 2)))
    legend(fig, 346, 286, [key("AlphaMissense", ALPHA, "o"), Patch(fc="#d5d8db", label="Range of seven predictors"),
                           key("FoldX ΔΔG", FOLD, "s")], 2)
    save(fig, 2)


def permutation():
    """A concrete exchange of two labels plus the full pooled estimands."""
    frame = pd.read_csv(BASE / "supplement/Table_S12_permutation.csv")
    frame = frame[(frame.gene == "KCNQ4") & (frame.dataset == "main")]
    assert len(frame) == 14 and set(frame.score) == set(ORDER)
    var = pd.read_csv(BASE / "supplement/Table_S2_kcnq4_assay_variants.csv")
    example = var[var.position.eq(93) & var.assay_class.isin(
        ["current_enhanced", "normal"])].sort_values("variant")
    assert example.variant.tolist() == ["R93G", "R93L", "R93Q", "R93W"]
    labels = example.assay_class.map({"current_enhanced":"Enhanced", "normal":"Normal"}).tolist()
    assert labels.count("Enhanced") == 2
    shuffled = [labels[i] for i in [1, 0, 3, 2]]
    fig = canvas(311)
    panel(fig, 3, 3, "A", "Shuffling labels at KCNQ4 arginine 93")
    def text(x, y, s, **opts):
        fig.text(x / WIDTH, 1 - y / 311, s, ha="center", va="center", **opts)
    def rule(y):
        fig.add_artist(Line2D([.01,.99], [1 - y / 311] * 2,
                              transform=fig.transFigure, lw=.5, color=RULE))
    for x, name in zip([38, 111, 201, 304, 403],
                       ["Variant", "Current / WT", "AlphaMissense", "Observed label", "One shuffle"]):
        text(x, 30, name, fontsize=8, weight="bold")
    rule(39)
    for i, row in enumerate(example.itertuples(index=False)):
        y = 49 + 15*i
        text(38, y, row.variant, fontsize=8.5)
        text(111, y, f"{row.current:.2f}", fontsize=8.5)
        text(201, y, f"{row.alphamissense:.4f}", fontsize=8.5)
        for x, label in [(304, labels[i]), (403, shuffled[i])]:
            text(x, y, label, fontsize=8.5)
            normal = label == "Normal"
            fig.add_artist(Line2D([(x-26)/WIDTH], [1-y/311], ls="",
                                  transform=fig.transFigure,
                                  marker="o" if normal else "D", ms=4.2,
                                  mec=INK, mew=.35, mfc=NORMAL if normal else GAIN))
    rule(104)
    axes_specs = (("B", "high", "Enhanced vs normal", 3, 77, GAIN, "D"),
                  ("C", "low", "Reduced vs normal", 235, 303, LOSS, "s"))
    for letter, side, label, left, x, color, marker in axes_specs:
        panel(fig, left, 117, letter, label)
        ax = axes(fig, x, 139, 144, 116)
        ax.set_xlim(.68,.88)
        ax.set_ylim(6.6,-.6)
        ax.set_xticks([.7,.75,.8,.85])
        ax.set_yticks(range(len(ORDER)), labels=ORDER)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=7.7)
        ax.set_xlabel("Pooled AUROC", labelpad=1.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, lw=.45, alpha=.42)
        ax.spines["left"].set_visible(False)
        subset = frame[frame.contrast == side + "_vs_reference"].set_index("score")
        for i, method in enumerate(ORDER):
            r = subset.loc[method]
            assert .68 < min(r.null_lo, r.observed_auroc) <= max(r.null_hi, r.observed_auroc) < .88
            ax.hlines(i+.135,r.null_lo,r.null_hi,lw=1.35,color=INK,zorder=1)
            ax.vlines([r.null_lo,r.null_hi],i+.045,i+.225,color=INK,lw=.65)
            ax.plot(r.expected_auroc,i+.135,"o",ms=3.7,mfc="white",mec=INK,mew=.85)
            ax.plot(r.observed_auroc,i-.155,marker,ms=4.65,mfc=color,mec=INK,mew=.45)
    legend(fig,WIDTH/2,299,[
        Line2D([],[],ls="",marker="D",ms=4.5,mec=INK,mew=.45,mfc=GAIN,label="Enhanced"),
        Line2D([],[],ls="",marker="s",ms=4.5,mec=INK,mew=.45,mfc=LOSS,label="Reduced"),
        Line2D([],[],color=INK,lw=1.25,marker="o",mfc="white",mec=INK,ms=4,
               label="Expected AUROC and central 95% of shuffles")],3)
    save(fig, 3)


def fig5():
    fig = canvas(435)
    panel(fig, 3, 3, "A", "Score distributions by functional class")
    t = pd.read_csv(BASE / "data" / "kcnq4_assay_table.csv")
    order = [("normal", "Normal", NORMAL)] + [(g, lab.replace(" ", "\n"), c) for g, lab, c, _, _ in CLASSES]
    rng = np.random.default_rng(2)
    for j, (col, label, limits) in enumerate([("alphamissense", "AlphaMissense score", (0, 1)),
                                              ("FoldX_sub", "FoldX ΔΔG (kcal/mol)", (-3, 9))]):
        ax = axes(fig, 36 + j * 232, 26, 184, 101)
        for i, (group, _, colour) in enumerate(order):
            values = t.loc[t.assay_class == group, col].dropna().values
            box(ax, values, i, colour, opacity=.15 if group.startswith("gating") else .29)
            points = values if len(values) < 300 else rng.choice(values, 300, replace=False)
            ax.scatter(i + rng.uniform(-.23, .23, len(points)), points.clip(*limits),
                       color=colour, alpha=.48, s=2.8, lw=0, rasterized=True, zorder=1)
        ax.set_xticks(range(len(order)), [lab for _, lab, _ in order], fontsize=7.5)
        ax.set(xlim=(-.5, 4.5), ylabel=label)
        if j:
            ax.set_yticks([-3, 0, 3, 6, 9])
            ax.set_ylim(-3.45, 9.55)
        else:
            ax.set_ylim(-.04, 1.05)
            ax.set_yticks(np.arange(0, 1.01, .25))

    panel(fig, 3, 163, "B", "Direction of the functional change")
    panel(fig, 246, 163, "C", "LoGoFunc predictions")
    ax = axes(fig, 72, 186, 156, 180)
    methods = sorted(PREDICTORS, key=lambda n: ALL[n]["enhanced_vs_reduced"]["auroc"])
    names = methods + ["FoldX", "LoGoFunc P(GoF)", "LoGoFunc direction"]
    labels = methods + ["FoldX ΔΔG", "P(GoF)", "P(GoF) − P(LoF)"]
    forest_axis(ax, labels, "AUROC for direction", (.1, .9))
    for i, n in enumerate(names):
        interval(ax, ALL[n]["enhanced_vs_reduced"], i - .29, INK, "s", True, 3.3)
        interval(ax, F["size"]["auroc"][n]["enhanced_vs_partial"], i, GAIN, "D", True, 3.4)
        interval(ax, ALL[n]["left_vs_right"], i + .29, INK, "s", False, 3.3)
    for y in (6.5, 7.5):
        ax.axhline(y, color=RULE, lw=.65)
    legend(fig, 119, 412, [key("Enhanced vs reduced current", INK, "s"),
                           key("Enhanced current vs partial loss", GAIN, "D"),
                           key("Leftward vs rightward shift", INK, "s", False)], 1)
    bx = axes(fig, 309, 186, 137, 180)
    rows = [K["logofunc_calls"][g] for g, _, _ in order]
    call_bars(bx, rows, [f"{lab.replace(chr(10), ' ')}\n({r['n']:,})" for (_, lab, _), r in zip(order, rows)],
              annotate=True)
    call_key(fig, 364, 410)
    save(fig, 4)


def fig6():
    fig = canvas(336)
    panel(fig, 3, 3, "A", "Functional changes along KCNQ4")
    seg = pd.read_csv(RES / "kcnq4_segments.csv")
    short = {"N_terminus": "N term", "S1-S2_linker": "S1-S2", "S2-S3_linker": "S2-S3",
             "S3-S4_linker": "S3-S4", "S4-S5_linker": "S4-S5", "S5-pore_helix_linker": "S5-P",
             "pore_helix": "P", "pore_helix-S6_linker": "P-S6", "C_terminus": "C term"}
    ax = axes(fig, 38, 26, 414, 101)
    x = np.arange(len(seg))
    ax.bar(x - .195, seg.pct_loss, width=.38, color=LOSS)
    ax.bar(x + .195, seg.pct_gain, width=.38, color=GAIN)
    ax.set_xticks(x, [f"{short.get(s, s)}\n({n:,})" for s, n in zip(seg.segment, seg.n)], fontsize=7.6)
    ax.set(xlim=(-.6, len(x) - .4), ylim=(0, 103), ylabel="Variants in segment (%)")
    ax.set_yticks([0, 25, 50, 75, 100])
    legend(fig, 378, 10, [Patch(fc=LOSS, label="Loss type"), Patch(fc=GAIN, label="Gain type")], 2)
    panel(fig, 3, 163, "B", "KCNQ4 stability models")
    panel(fig, 232, 163, "C", "Subunit interfaces in the clinical panel")
    bx = axes(fig, 38, 187, 175, 112)
    data = K["auroc"]["cryoem_7byl"]
    engines = ["FoldX", "Rosetta", "Foldetta"]
    for i, method in enumerate(engines):
        for offset, model in [(-.12, "subunit"), (.12, "assembly")]:
            est = data[f"{method} ({model})"]["current_reduced_vs_normal"]
            bx.plot([i + offset] * 2, [est["lo"], est["hi"]], color=INK, lw=1.15)
            bx.plot(i + offset, est["auroc"], marker="o", ms=5, mec=INK,
                    mfc="white" if model == "subunit" else INK)
    bx.set_xticks(range(3), engines)
    bx.set(xlim=(-.5, 2.5), ylim=(.5, .8), ylabel="AUROC for reduced current")
    bx.set_yticks(np.arange(.5, .801, .05))
    legend(fig, 124, 326, [key("Subunit", INK, "o", False, False), key("Assembly", INK, "o", True, False)], 2)
    cx = axes(fig, 266, 187, 187, 112)
    st = P["structural"]
    n = np.array([st["per_gene_mapped"][g] for g in GENES])
    k = np.array([st["per_gene_interface_n"][g] for g in GENES])
    # Wilson 95% intervals for the percentage of mapped variants at an interface.
    ph, z = k / n, 1.959964
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    x = np.arange(len(GENES))
    cx.bar(x, ph * 100, width=.63, color=INTERFACE)
    bars = cx.errorbar(x, ph * 100, yerr=100 * np.array([ph - centre + half, centre + half - ph]),
                fmt="none", ecolor=INK, lw=1.05, capsize=2.3)
    ref = cx.axhline(st["pct_interface"], color=INK, ls=DASH, lw=.75)
    for mark in [ref, *bars[1], *bars[2]]:
        mark.set_path_effects([effects.withStroke(linewidth=1.9, foreground="white")])
    cx.set_xticks(x, [f"{g}\n({count})" for g, count in zip(GENES, n)], fontsize=7.6)
    cx.set(xlim=(-.55, len(x) - .45), ylim=(0, 100), ylabel="At a subunit interface (%)")
    cx.set_yticks([0, 25, 50, 75, 100])
    save(fig, "S3")


def replication():
    c = json.loads((RES/"controls.json").read_text())
    q = json.loads((RES/"kcnq1.json").read_text())["snv"]
    h = pd.read_csv(BASE/"replication/current/kcnh2_auroc.csv")
    h = h[h.rule=="sqrt_2sd"].set_index(["scope","contrast","score"]).to_dict("index")
    fig = canvas(351)
    panel(fig, 2, 3, "A", "AlphaMissense AUROC across assay groups")
    def show(ax, r, y, color, marker):
        interval(ax, dict(r,auroc=r.get("estimate",r.get("auroc"))),y,color,marker,True,4.6)
    labels = ["KCNQ4   current", "KCNH2   tail current", "KCNQ1   function score"]
    for j, (ck, hk, qk, title) in enumerate([("all","pooled","pooled","Across the protein"),("eligible_pool","eligible_pool","eligible","Eligible residues"),("same_site","within_residue","within","Within residues")]):
        ax = axes(fig, 105+120*j, 47, 99, 82)
        forest_axis(ax, labels if j==0 else [""]*3, "", (.2,1))
        ax.set_title(title, fontsize=8.5, pad=6)
        for i, (name, t, co, marker) in enumerate([("reduced","low",LOSS,"o"), ("enhanced","high",GAIN,"D")]):
            off = (i-.5)*.38
            show(ax,c[ck][name+"_vs_normal"]["AlphaMissense"],off,co,marker)
            show(ax,h[hk,t+"_vs_reference","AlphaMissense"],1+off,co,marker)
            show(ax,q[qk][t+"_normal"]["AlphaMissense"],2+off,co,marker)
    legend(fig, WIDTH/2, 160, [key("Lower vs reference", LOSS,"o"),key("Higher vs reference", GAIN,"D")],2)
    panel(fig, 2, 183, "B", "LoGoFunc AUROC for higher versus lower assay values")
    for j,(ck,hk,qk,title) in enumerate([("direction_pooled","pooled","pooled","Across the protein"),("direction_within","within_residue","within","Within residues")]):
        ax = axes(fig, 68+j*200, 222, 174, 87)
        forest_axis(ax,["KCNQ4","KCNH2","KCNQ1"] if j==0 else [""]*3,"",(.2,1))
        ax.set_title(title,fontsize=8.5,pad=5)
        for i,(name,co,marker) in enumerate([("neutral",NORMAL,"s"),("margin",INTERFACE,"o")]):
            off = (i-.5)*.4
            show(ax,c[ck]["enhanced_vs_reduced"][name],off,co,marker)
            show(ax,h[hk,"high_vs_low","LoGoFunc "+name],1+off,co,marker)
            show(ax,q[qk]["high_low"][name],2+off,co,marker)
    legend(fig, WIDTH/2, 339, [key("P(neutral)",NORMAL,"s"),key("P(GoF) − P(LoF)",INTERFACE,"o")],2)
    save(fig, 5)


if __name__ == "__main__":
    for draw in (fig1, fig2, fig3, fig4, permutation, fig5, fig6, replication):
        draw()
