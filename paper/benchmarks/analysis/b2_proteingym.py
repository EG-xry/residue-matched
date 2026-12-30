#!/usr/bin/env python3
"""Position and substitution in the ProteinGym substitution benchmark.

For every assay and every zero-shot model distributed with ProteinGym v1.3
this script asks how much of a model's benchmark performance comes from the
residue a substitution falls at and how much from the replacement itself.

Stage 1 (needs the downloaded ProteinGym files, see PROVENANCE below):
    python3 -I b2_proteingym.py compute /path/to/proteingym
Stage 2 (needs only the tables written by stage 1):
    python3 -I b2_proteingym.py summary

Only single substitutions are used. A substitution is "low" when ProteinGym
labels it unfit (DMS_score_bin == 0) and "reference" otherwise. Every model
score is oriented as in ProteinGym (higher means fitter), so the damage score
used for AUROC is its negative.

Statistics per assay and model
    auc_all            low against reference substitutions anywhere in the protein
    auc_altered_fixed  low substitutions at eligible residues against all reference
    auc_eligible       low against reference, both restricted to eligible residues
    auc_within         van Elteren combination of the AUROC inside each residue
    auc_expected       exact expectation of auc_all when labels are shuffled
                       inside residues, so that only position carries signal
    rho_all            Spearman correlation with the assay score (ProteinGym metric)
    rho_residue_mean   the same after each score is replaced by its residue mean
    rho_within         mean within-residue Spearman correlation
    icc                share of the model's score variance that lies between residues

An eligible residue has at least one low and one reference substitution.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RESULTS = BASE / "results"
TABLES = BASE / "tables"

SEED = 20261223
BOOT = 10000
MIN_ELIGIBLE = 20          # residues with both classes needed for an assay to enter
MIN_PER_RESIDUE = 5        # substitutions needed for a within-residue correlation
EXTRA = ["BLOSUM62", "Assay_residue_mean"]

PROVENANCE = {
    "source": "ProteinGym v1.3, https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/",
    "files": ["DMS_substitutions.csv", "DMS_ProteinGym_substitutions.zip", "zero_shot_substitutions_scores.zip"],
    "model_types": "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/config.json",
    "licence": "MIT",
}

AA = "ARNDCQEGHILKMFPSTWYV"
B62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
_M = np.array(B62.split(), dtype=float).reshape(20, 20)
assert np.allclose(_M, _M.T)
BLOSUM62 = {(a, b): _M[i, j] for i, a in enumerate(AA) for j, b in enumerate(AA)}


# ---------------------------------------------------------------- statistics
def auc_columns(damage: np.ndarray, low: np.ndarray) -> np.ndarray:
    """AUROC of every column for low against the rest; ties count one half."""
    a = int(low.sum())
    b = len(low) - a
    if a == 0 or b == 0:
        return np.full(damage.shape[1], np.nan)
    ranks = rankdata(damage, axis=0)
    return (ranks[low].sum(axis=0) - a * (a + 1) / 2) / (a * b)


def soft_auc(score: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """Weighted Mann-Whitney statistic, sum_ij p_i q_j K(s_i, s_j) / (sum p * sum q).

    With p = a_r / n_r and q = b_r / n_r for the residue r of each substitution
    this is the exact expectation of the pooled AUROC when the a_r low labels
    of every residue are reassigned at random among its n_r substitutions.
    """
    values, inverse = np.unique(score, return_inverse=True)
    mass = np.bincount(inverse, weights=q, minlength=len(values))
    below = np.cumsum(mass) - mass
    kernel = below[inverse] + 0.5 * mass[inverse]
    return float((p * kernel).sum() / (p.sum() * q.sum()))


def within_pairs(low: np.ndarray, code: np.ndarray, n_res: int):
    """Index pairs (low, reference) inside eligible residues with van Elteren weights."""
    a = np.bincount(code, weights=low, minlength=n_res)
    n = np.bincount(code, minlength=n_res).astype(float)
    b = n - a
    order = np.argsort(code, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(n).astype(int)])
    left, right, weight = [], [], []
    for r in np.flatnonzero((a > 0) & (b > 0)):
        members = order[bounds[r]:bounds[r + 1]]
        lo = members[low[members]]
        hi = members[~low[members]]
        left.append(np.repeat(lo, len(hi)))
        right.append(np.tile(hi, len(lo)))
        weight.append(np.full(len(lo) * len(hi), 1.0 / (n[r] + 1.0)))
    if not left:
        return None
    return np.concatenate(left), np.concatenate(right), np.concatenate(weight), a, b, n


def within_auc(damage: np.ndarray, pairs) -> np.ndarray:
    i, j, w = pairs[:3]
    out = np.empty(damage.shape[1])
    for c in range(damage.shape[1]):        # column by column keeps memory small
        x, y = damage[i, c], damage[j, c]
        out[c] = (w * ((x > y) + 0.5 * (x == y))).sum() / w.sum()
    return out


def spearman_columns(score: np.ndarray, target: np.ndarray) -> np.ndarray:
    rs = rankdata(score, axis=0)
    rt = rankdata(target)
    rs = rs - rs.mean(axis=0)
    rt = rt - rt.mean()
    denom = np.sqrt((rs ** 2).sum(axis=0) * (rt ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (rs * rt[:, None]).sum(axis=0) / denom, np.nan)


def group_sum(x: np.ndarray, code: np.ndarray, n_res: int) -> np.ndarray:
    out = np.zeros((n_res,) + x.shape[1:])
    np.add.at(out, code, x)
    return out


def residue_means(score: np.ndarray, code: np.ndarray, n_res: int) -> np.ndarray:
    n = np.bincount(code, minlength=n_res).astype(float)
    return (group_sum(score, code, n_res) / n[:, None])[code]


def within_spearman(score: np.ndarray, target: np.ndarray, code: np.ndarray, n_res: int):
    """Mean Spearman correlation inside residues, weighted by n_r - 1.

    Residues need MIN_PER_RESIDUE substitutions and a non-constant assay score.
    A model that gives one score to the whole residue contributes zero.
    """
    n = np.bincount(code, minlength=n_res).astype(float)
    frame = pd.DataFrame(score)
    rs = frame.groupby(code).rank().to_numpy()
    rt = pd.Series(target).groupby(code).rank().to_numpy()
    centre = (n[code] + 1.0) / 2.0
    rs = rs - centre[:, None]
    rt = rt - centre
    sxy = group_sum(rs * rt[:, None], code, n_res)
    sxx = group_sum(rs ** 2, code, n_res)
    syy = group_sum((rt ** 2)[:, None], code, n_res)[:, 0]
    keep = (n >= MIN_PER_RESIDUE) & (syy > 0)
    if not keep.any():
        return np.full(score.shape[1], np.nan), 0
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = sxy[keep] / np.sqrt(sxx[keep] * syy[keep, None])
    rho = np.where(sxx[keep] > 0, rho, 0.0)
    w = (n[keep] - 1.0)[:, None]
    return (w * rho).sum(axis=0) / w.sum(), int(keep.sum())


def icc_columns(score: np.ndarray, code: np.ndarray, n_res: int) -> np.ndarray:
    """One-way intraclass correlation, the share of variance between residues."""
    n = np.bincount(code, minlength=n_res).astype(float)
    total = len(code)
    means = group_sum(score, code, n_res) / n[:, None]
    grand = score.mean(axis=0)
    msb = (n[:, None] * (means - grand) ** 2).sum(axis=0) / (n_res - 1)
    msw = ((score - means[code]) ** 2).sum(axis=0) / (total - n_res)
    n0 = (total - (n ** 2).sum() / total) / (n_res - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (msb - msw) / (msb + (n0 - 1.0) * msw)


# ------------------------------------------------------------------- stage 1
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def one_assay(row, folder: Path, models: list[str]):
    usecols = ["mutant", "DMS_score", "DMS_score_bin"] + models
    d = pd.read_csv(folder / "zero_shot" / row.DMS_filename, usecols=usecols)
    total = len(d)
    d = d[~d["mutant"].str.contains(":")].copy()
    d = d[d["DMS_score"].notna() & d["DMS_score_bin"].notna()]
    singles = len(d)
    missing_models = [m for m in models if d[m].isna().all()]
    used = [m for m in models if m not in missing_models]
    complete = d[used].notna().all(axis=1)
    dropped = int((~complete).sum())
    d = d[complete].reset_index(drop=True)

    wt = d["mutant"].str[0]
    mt = d["mutant"].str[-1]
    pos = d["mutant"].str[1:-1].astype(int).to_numpy()
    uniq, code = np.unique(pos, return_inverse=True)
    n_res = len(uniq)
    target = d["DMS_score"].to_numpy(float)
    low = d["DMS_score_bin"].to_numpy() == 0

    n = np.bincount(code, minlength=n_res).astype(float)
    sums = np.bincount(code, weights=target, minlength=n_res)
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = (sums[code] - target) / (n[code] - 1.0)
    loo = np.where(n[code] > 1, loo, target.mean())
    blosum = np.array([BLOSUM62[(a, b)] for a, b in zip(wt, mt)])

    names = used + EXTRA
    fit = np.column_stack([d[used].to_numpy(float), blosum, loo])
    damage = -fit

    pairs = within_pairs(low, code, n_res)
    a_tot, b_tot = int(low.sum()), int((~low).sum())
    assay_icc = float(icc_columns(target[:, None], code, n_res)[0]) if n_res > 1 and len(target) > n_res else np.nan
    info = dict(
        DMS_id=row.DMS_id, UniProt_ID=row.UniProt_ID, selection=row.coarse_selection_type,
        taxon=row.taxon, binarization=row.DMS_binarization_method, variants_in_file=total,
        single_substitutions=singles, dropped_incomplete=dropped, used=len(d), residues=n_res,
        low=a_tot, reference=b_tot, models_missing=";".join(missing_models), assay_score_icc=assay_icc,
    )
    if pairs is None:
        info.update(eligible_residues=0, same_residue_pairs=0, same_residue_pair_share=0.0,
                    eligible_low=0, eligible_reference=0, residues_for_within_rho=0)
        return info, None
    i, j, w, a, b, n = pairs
    elig_res = (a > 0) & (b > 0)
    elig = elig_res[code]
    info.update(
        eligible_residues=int(elig_res.sum()), same_residue_pairs=int(len(i)),
        same_residue_pair_share=float(len(i) / (a_tot * b_tot)),
        eligible_low=int((low & elig).sum()), eligible_reference=int((~low & elig).sum()),
    )

    out = pd.DataFrame({"DMS_id": row.DMS_id, "model": names})
    out["auc_all"] = auc_columns(damage, low)
    fixed = (low & elig) | ~low
    out["auc_altered_fixed"] = auc_columns(damage[fixed], low[fixed])
    out["auc_eligible"] = auc_columns(damage[elig], low[elig])
    out["auc_within"] = within_auc(damage, pairs)
    p, q = (a / n)[code], (b / n)[code]
    out["auc_expected"] = [soft_auc(damage[:, c], p, q) for c in range(damage.shape[1])]
    out["rho_all"] = spearman_columns(fit, target)
    out["rho_residue_mean"] = spearman_columns(residue_means(fit, code, n_res), target)
    rho_w, n_rho = within_spearman(fit, target, code, n_res)
    out["rho_within"] = rho_w
    out["icc"] = icc_columns(fit, code, n_res)
    info["residues_for_within_rho"] = n_rho
    # the leave-one-out residue mean has no meaning inside a residue
    hide = out["model"] == "Assay_residue_mean"
    out.loc[hide, ["auc_within", "rho_within", "icc", "rho_residue_mean"]] = np.nan
    return info, out


def compute(folder: Path) -> None:
    ref = pd.read_csv(folder / "DMS_substitutions.csv")
    config = json.load(open(folder / "meta" / "config.json"))["model_list_zero_shot_substitutions_DMS"]
    clean = json.load(open(folder / "meta" / "proteingym_constants.json"))["clean_names"]
    header = pd.read_csv(folder / "zero_shot" / ref.DMS_filename[0], nrows=0).columns
    models = [c for c in header if c in config]
    assert len(models) == 95, len(models)
    TABLES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({
        "model": models,
        "name": [clean.get(m, m) for m in models],
        "model_type": [config[m]["model_type"] for m in models],
    }).to_csv(RESULTS / "proteingym_models.csv", index=False)

    infos, parts = [], []
    start = time.time()
    for k, row in enumerate(ref.itertuples(index=False)):
        info, out = one_assay(row, folder, models)
        infos.append(info)
        if out is not None:
            parts.append(out)
        print(f"{k + 1:3d}/{len(ref)} {row.DMS_id:48s} used {info['used']:6d} "
              f"eligible {info['eligible_residues']:5d} dropped {info['dropped_incomplete']:5d} "
              f"{time.time() - start:6.0f}s", flush=True)
    pd.DataFrame(infos).to_csv(RESULTS / "proteingym_assays.csv", index=False)
    pd.concat(parts, ignore_index=True).round(6).to_csv(RESULTS / "proteingym_assay_model.csv", index=False)
    prov = dict(PROVENANCE)
    prov["sha256"] = {f: sha256(folder / f) for f in PROVENANCE["files"] if (folder / f).exists()}
    prov["sha256"]["config.json"] = sha256(folder / "meta" / "config.json")
    json.dump(prov, open(RESULTS / "proteingym_provenance.json", "w"), indent=1)


# ------------------------------------------------------------------- stage 2
STATS = ["auc_all", "auc_altered_fixed", "auc_eligible", "auc_within", "auc_expected",
         "rho_all", "rho_residue_mean", "rho_within", "icc"]


def hierarchical(table: pd.DataFrame, value: str) -> float:
    """ProteinGym aggregation: mean within protein, then within selection type, then overall."""
    by_protein = table.groupby(["selection", "UniProt_ID"])[value].mean()
    return float(by_protein.groupby("selection").mean().mean())


def protein_matrix(table: pd.DataFrame, value: str):
    """Protein means of one statistic with the weight each protein carries overall."""
    by_protein = table.groupby(["selection", "UniProt_ID"])[value].mean().reset_index()
    counts = by_protein.groupby("selection")["UniProt_ID"].transform("count")
    by_protein["weight"] = 1.0 / counts
    return by_protein


def boot_hier(frame: pd.DataFrame, columns: list[str], rng) -> dict:
    """Bootstrap over proteins inside each selection type for hierarchical means.

    frame has one row per assay with the columns to be averaged. Returns the
    estimate and percentile interval for every column.
    """
    prot = frame.groupby(["selection", "UniProt_ID"])[columns].mean().reset_index()
    est = prot.groupby("selection")[columns].mean().mean()
    groups = [g[columns].to_numpy() for _, g in prot.groupby("selection")]
    draws = np.zeros((BOOT, len(columns)))
    for g in groups:
        idx = rng.integers(0, len(g), size=(BOOT, len(g)))
        draws += g[idx].mean(axis=1)
    draws /= len(groups)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {c: {"est": float(est[c]), "lo": float(lo[k]), "hi": float(hi[k])}
            for k, c in enumerate(columns)}


def summary() -> None:
    rng = np.random.default_rng(SEED)
    assays = pd.read_csv(RESULTS / "proteingym_assays.csv")
    scores = pd.read_csv(RESULTS / "proteingym_assay_model.csv")
    models = pd.read_csv(RESULTS / "proteingym_models.csv")
    keep = assays[assays["eligible_residues"] >= MIN_ELIGIBLE]
    scores = scores.merge(keep[["DMS_id", "UniProt_ID", "selection", "binarization"]], on="DMS_id")
    out: dict = {
        "rule": {"min_eligible_residues": MIN_ELIGIBLE, "min_substitutions_for_within_rho": MIN_PER_RESIDUE,
                 "bootstrap": BOOT, "seed": SEED},
        "assays": {
            "all": int(len(assays)), "included": int(len(keep)),
            "proteins_included": int(keep["UniProt_ID"].nunique()),
            "by_selection": keep["selection"].value_counts().to_dict(),
            "single_substitutions": int(keep["used"].sum()),
            "dropped_incomplete": int(keep["dropped_incomplete"].sum()),
            "pair_share_median": float(keep["same_residue_pair_share"].median()),
            "pair_share_quartiles": [float(keep["same_residue_pair_share"].quantile(q)) for q in (0.25, 0.75)],
            "eligible_residues_median": float(keep["eligible_residues"].median()),
            "eligible_share_of_residues_median": float((keep["eligible_residues"] / keep["residues"]).median()),
            "low_at_eligible_share_median": float((keep["eligible_low"] / keep["low"]).median()),
        },
    }

    # per model hierarchical means, with ranks under each control choice
    rows = []
    for name, part in scores.groupby("model"):
        row = {"model": name, "assays": int(part["DMS_id"].nunique())}
        for s in STATS:
            row[s] = hierarchical(part.dropna(subset=[s]), s) if part[s].notna().any() else np.nan
        rows.append(row)
    per_model = pd.DataFrame(rows).merge(models, on="model", how="left")
    per_model.loc[per_model["model"] == "BLOSUM62", ["name", "model_type"]] = ["BLOSUM62", "Substitution matrix"]
    per_model.loc[per_model["model"] == "Assay_residue_mean", ["name", "model_type"]] = [
        "Residue mean of the assay", "Assay itself"]
    per_model["position_share"] = (per_model["auc_expected"] - 0.5) / (per_model["auc_all"] - 0.5)
    ranked = per_model[~per_model["model"].isin(EXTRA)].copy()
    for s in ["auc_all", "auc_within", "rho_all", "rho_within"]:
        ranked["rank_" + s] = ranked[s].rank(ascending=False).astype(int)
    per_model = per_model.merge(ranked[["model"] + [c for c in ranked if c.startswith("rank_")]], on="model", how="left")
    per_model = per_model.sort_values("auc_all", ascending=False)
    per_model.round(4).to_csv(TABLES / "Table_S20_proteingym_models.csv", index=False)

    published = ranked.set_index("model")
    out["models"] = {
        "n": int(len(ranked)),
        "spearman_rank_all_vs_within_auc": float(ranked["auc_all"].corr(ranked["auc_within"], method="spearman")),
        "spearman_rank_all_vs_within_rho": float(ranked["rho_all"].corr(ranked["rho_within"], method="spearman")),
        "pearson_all_vs_expected_auc": float(ranked["auc_all"].corr(ranked["auc_expected"])),
        "range_auc_all": [float(ranked["auc_all"].min()), float(ranked["auc_all"].max())],
        "range_auc_within": [float(ranked["auc_within"].min()), float(ranked["auc_within"].max())],
        "range_auc_expected": [float(ranked["auc_expected"].min()), float(ranked["auc_expected"].max())],
        "range_icc": [float(ranked["icc"].min()), float(ranked["icc"].max())],
        "median_icc": float(ranked["icc"].median()),
        "median_position_share": float(ranked["position_share"].median()),
        "top_all": ranked.sort_values("auc_all", ascending=False)["model"].head(10).tolist(),
        "top_within": ranked.sort_values("auc_within", ascending=False)["model"].head(10).tolist(),
        "largest_rank_changes": (ranked.assign(change=ranked["rank_auc_all"] - ranked["rank_auc_within"])
                                 .sort_values("change")[["model", "rank_auc_all", "rank_auc_within", "change"]]
                                 .pipe(lambda t: pd.concat([t.head(6), t.tail(6)])).to_dict("records")),
        "below_blosum_within": int((ranked["auc_within"] < float(
            per_model.loc[per_model["model"] == "BLOSUM62", "auc_within"].iloc[0])).sum()),
    }
    by_type = ranked.groupby("model_type")[STATS + ["position_share"]].mean()
    by_type["models"] = ranked.groupby("model_type").size()
    out["model_types"] = json.loads(by_type.round(4).to_json(orient="index"))

    # paired contrasts with intervals from a bootstrap over proteins
    wide = {s: scores.pivot(index="DMS_id", columns="model", values=s) for s in STATS}
    meta = keep.set_index("DMS_id")[["UniProt_ID", "selection", "binarization"]]
    best_all = published["auc_all"].idxmax()
    best_within = published["auc_within"].idxmax()
    focus = list(dict.fromkeys([best_all, best_within, "ESM1b", "Site_Independent", "GEMME", "TranceptEVE_L"]))
    out["focus_models"] = focus
    contrasts = {}
    for m in focus + ["BLOSUM62"]:
        frame = meta.copy()
        frame["all"] = wide["auc_all"][m]
        frame["altered_fixed"] = wide["auc_altered_fixed"][m]
        frame["eligible"] = wide["auc_eligible"][m]
        frame["within"] = wide["auc_within"][m]
        frame["expected"] = wide["auc_expected"][m]
        frame["swap"] = frame["eligible"] - frame["altered_fixed"]
        frame["within_minus_all"] = frame["within"] - frame["all"]
        frame["all_minus_expected"] = frame["all"] - frame["expected"]
        frame["minus_blosum_within"] = frame["within"] - wide["auc_within"]["BLOSUM62"]
        frame["minus_blosum_all"] = frame["all"] - wide["auc_all"]["BLOSUM62"]
        frame["rho_all"] = wide["rho_all"][m]
        frame["rho_residue_mean"] = wide["rho_residue_mean"][m]
        frame["rho_within"] = wide["rho_within"][m]
        frame["rho_within_minus_blosum"] = frame["rho_within"] - wide["rho_within"]["BLOSUM62"]
        frame["icc"] = wide["icc"][m]
        cols = [c for c in frame.columns if c not in ("UniProt_ID", "selection", "binarization")]
        contrasts[m] = boot_hier(frame.dropna(subset=["within"]), cols, rng)
        contrasts[m]["assays_within_above_blosum"] = int((frame["minus_blosum_within"] > 0).sum())
        contrasts[m]["assays_all_above_expected"] = int((frame["all_minus_expected"] > 0).sum())
    out["contrasts"] = contrasts

    # every model against the substitution matrix inside residues
    base_auc, base_rho = wide["auc_within"]["BLOSUM62"], wide["rho_within"]["BLOSUM62"]
    names = [m for m in wide["auc_within"].columns if m not in EXTRA]
    frame = meta.copy()
    for m in names:
        frame["auc:" + m] = wide["auc_within"][m] - base_auc
        frame["rho:" + m] = wide["rho_within"][m] - base_rho
        frame["gap:" + m] = (wide["auc_all"][m] - wide["auc_all"]["BLOSUM62"]) - (wide["auc_within"][m] - base_auc)
        frame["pos:" + m] = wide["auc_all"][m] - wide["auc_expected"][m]
    res = boot_hier(frame.dropna(), [c for c in frame.columns if ":" in c], rng)
    versus = pd.DataFrame({
        "model": names,
        "within_auc_minus_blosum62": [res["auc:" + m]["est"] for m in names],
        "auc_lower": [res["auc:" + m]["lo"] for m in names], "auc_upper": [res["auc:" + m]["hi"] for m in names],
        "within_rho_minus_blosum62": [res["rho:" + m]["est"] for m in names],
        "rho_lower": [res["rho:" + m]["lo"] for m in names], "rho_upper": [res["rho:" + m]["hi"] for m in names],
        "across_minus_expected": [res["pos:" + m]["est"] for m in names],
        "across_minus_expected_lower": [res["pos:" + m]["lo"] for m in names],
        "across_minus_expected_upper": [res["pos:" + m]["hi"] for m in names],
    })
    versus.round(4).to_csv(TABLES / "Table_S20b_proteingym_models_vs_matrix.csv", index=False)
    out["versus_blosum62"] = {
        "auc_above": int((versus["auc_lower"] > 0).sum()), "auc_below": int((versus["auc_upper"] < 0).sum()),
        "auc_not_separated": int(((versus["auc_lower"] <= 0) & (versus["auc_upper"] >= 0)).sum()),
        "rho_above": int((versus["rho_lower"] > 0).sum()), "rho_below": int((versus["rho_upper"] < 0).sum()),
        "rho_not_separated": int(((versus["rho_lower"] <= 0) & (versus["rho_upper"] >= 0)).sum()),
        "auc_not_separated_models": versus.loc[(versus["auc_lower"] <= 0) & (versus["auc_upper"] >= 0), "model"].tolist(),
        "largest_auc_gain": float(versus["within_auc_minus_blosum62"].max()),
        "median_auc_gain": float(versus["within_auc_minus_blosum62"].median()),
        "all_above_expected": int((versus["across_minus_expected_lower"] > 0).sum()),
    }
    out["assay_score_icc"] = boot_hier(keep.dropna(subset=["assay_score_icc"]), ["assay_score_icc"], rng)["assay_score_icc"]
    out["assay_score_icc"]["median"] = float(keep["assay_score_icc"].median())

    frame = meta.copy()
    frame["oracle_all"] = wide["auc_all"]["Assay_residue_mean"]
    frame["oracle_rho"] = wide["rho_all"]["Assay_residue_mean"]
    frame["best_all"] = wide["auc_all"][best_all]
    frame["best_minus_oracle"] = frame["best_all"] - frame["oracle_all"]
    out["assay_residue_mean"] = boot_hier(frame.dropna(), ["oracle_all", "oracle_rho", "best_minus_oracle"], rng)

    # the same summaries inside each selection type and each binarisation rule
    split = {}
    for label, column in (("selection", "selection"), ("binarization", "binarization")):
        for value, ids in meta.groupby(column).groups.items():
            part = scores[scores["DMS_id"].isin(ids)]
            entry = {"assays": int(len(ids))}
            for m in [best_all, best_within, "BLOSUM62"]:
                sub = part[part["model"] == m]
                entry[m] = {s: float(sub.groupby("UniProt_ID")[s].mean().mean())
                            for s in ["auc_all", "auc_expected", "auc_eligible", "auc_within", "rho_all", "rho_within"]}
            sub = part[~part["model"].isin(EXTRA)].groupby("model")[["auc_all", "auc_within"]].mean()
            entry["rank_correlation_all_vs_within"] = float(sub["auc_all"].corr(sub["auc_within"], method="spearman"))
            split[f"{label}:{value}"] = entry
    out["splits"] = split

    # sensitivity of the headline numbers to the inclusion rule
    sens = {}
    full = pd.read_csv(RESULTS / "proteingym_assay_model.csv").merge(
        assays[["DMS_id", "UniProt_ID", "selection", "eligible_residues"]], on="DMS_id")
    for cut in (10, 20, 50, 100):
        part = full[full["eligible_residues"] >= cut]
        entry = {"assays": int(part["DMS_id"].nunique())}
        for m in [best_all, best_within, "BLOSUM62"]:
            sub = part[part["model"] == m]
            entry[m] = {s: hierarchical(sub, s) for s in ["auc_all", "auc_expected", "auc_within"]}
        sens[str(cut)] = entry
    out["sensitivity_min_eligible"] = sens

    # per assay table for the supplement: counts and the focus models
    table = keep[["DMS_id", "UniProt_ID", "selection", "binarization", "used", "residues", "low", "reference",
                  "eligible_residues", "same_residue_pairs", "same_residue_pair_share"]].copy()
    for m in [best_all, best_within, "BLOSUM62"]:
        for s in ["auc_all", "auc_expected", "auc_eligible", "auc_within"]:
            table[f"{m}:{s}"] = table["DMS_id"].map(wide[s][m])
    table["best_within_model"] = table["DMS_id"].map(wide["auc_within"].drop(columns=EXTRA).idxmax(axis=1))
    table["best_within_auc"] = table["DMS_id"].map(wide["auc_within"].drop(columns=EXTRA).max(axis=1))
    table["models_above_blosum_within"] = table["DMS_id"].map(
        wide["auc_within"].drop(columns=EXTRA).gt(wide["auc_within"]["BLOSUM62"], axis=0).sum(axis=1))
    table.round(5).to_csv(TABLES / "Table_S21_proteingym_assays.csv", index=False)
    out["per_assay"] = {
        "median_models_above_blosum_within": float(table["models_above_blosum_within"].median()),
        "assays_where_best_all_model_beats_blosum_within": int(
            (table[f"{best_all}:auc_within"] > table["BLOSUM62:auc_within"]).sum()),
        "median_best_within_auc": float(table["best_within_auc"].median()),
    }
    json.dump(out, open(RESULTS / "proteingym.json", "w"), indent=1)
    print(json.dumps(out["assays"], indent=1))
    print(json.dumps(out["models"], indent=1))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "compute":
        compute(Path(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "summary":
        summary()
    else:
        sys.exit(__doc__)
