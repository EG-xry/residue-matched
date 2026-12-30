#!/usr/bin/env python3
"""Check that the ProteinGym files are read and aggregated as ProteinGym does.

    python3 -I b2_validate.py /path/to/proteingym

Recomputes the leaderboard statistics the way the benchmark defines them (every
variant of every one of the 217 assays, multiple substitutions included; Spearman
correlation and AUROC per assay; mean within protein, then within selection type,
then across the five types) and compares them with the published summary tables
(meta/published_spearman.csv and meta/published_auc.csv, taken from the ProteinGym
repository on the date in the provenance file).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parent.parent


def main(folder: Path) -> None:
    ref = pd.read_csv(folder / "DMS_substitutions.csv")
    models = pd.read_csv(BASE / "results" / "proteingym_models.csv")
    names = models["model"].tolist()
    rows = []
    for row in ref.itertuples(index=False):
        d = pd.read_csv(folder / "zero_shot" / row.DMS_filename, usecols=["DMS_score", "DMS_score_bin"] + names)
        x = d[names].to_numpy(float)
        t = d["DMS_score"].to_numpy(float)
        rx = rankdata(x, axis=0)
        rt = rankdata(t)
        rx -= rx.mean(axis=0)
        rt -= rt.mean()
        rho = (rx * rt[:, None]).sum(axis=0) / np.sqrt((rx ** 2).sum(axis=0) * (rt ** 2).sum())
        fit = d["DMS_score_bin"].to_numpy() == 1
        a, b = int(fit.sum()), int((~fit).sum())
        auc = (rankdata(x, axis=0)[fit].sum(axis=0) - a * (a + 1) / 2) / (a * b) if a and b else np.full(len(names), np.nan)
        for k, m in enumerate(names):
            rows.append((row.DMS_id, row.UniProt_ID, row.coarse_selection_type, m, rho[k], auc[k]))
    t = pd.DataFrame(rows, columns=["DMS_id", "UniProt_ID", "selection", "model", "rho", "auc"])

    def hier(value):
        p = t.groupby(["model", "selection", "UniProt_ID"])[value].mean()
        return p.groupby(["model", "selection"]).mean().groupby("model").mean()

    mine = pd.DataFrame({"rho": hier("rho"), "auc": hier("auc")}).reset_index().merge(models, on="model")
    out = {"assays": int(t["DMS_id"].nunique()), "models": len(names)}
    for key, file, column in (("rho", "published_spearman.csv", "Average_Spearman"),
                              ("auc", "published_auc.csv", "Average_AUC")):
        pub = pd.read_csv(folder / "meta" / file)
        both = mine.merge(pub[["Model_name", column]], left_on="name", right_on="Model_name", how="left")
        both["difference"] = both[key] - both[column]
        matched = both.dropna(subset=[column])
        out[key] = {
            "models_matched_by_name": int(len(matched)),
            "unmatched": both.loc[both[column].isna(), "name"].tolist(),
            "largest_absolute_difference": float(matched["difference"].abs().max()),
            "mean_absolute_difference": float(matched["difference"].abs().mean()),
            "within_rounding": int((matched["difference"].abs() <= 0.0015).sum()),
            "examples": {r["name"]: [round(float(r[key]), 4), float(r[column])]
                         for _, r in matched.sort_values(key, ascending=False).head(5).iterrows()},
            "worst": {r["name"]: [round(float(r[key]), 4), float(r[column])]
                      for _, r in matched.reindex(matched["difference"].abs().sort_values(ascending=False).index).head(4).iterrows()},
        }
    json.dump(out, open(BASE / "results" / "proteingym_validation.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
