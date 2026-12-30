"""Independent offline regression checks for the 12 December 2026 KCNQ4 snapshot.

Run after a1, a2 and a5. Uses the canonical dbNSFP export as a second way
to verify all genomic joins, and SciPy ranks to verify both exclusion sets.
"""
from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def main():
    root = Path(__file__).resolve().parent.parent
    data, res = root / "data", root / "results"
    with gzip.open(data / "clinvar_kcnq4_esummary_2026-12-12.json.gz", "rt") as f:
        records = json.load(f)
    cv = pd.read_csv(root / "supplement" / "Table_S7_clinvar_alleles.csv",
                     dtype={"clinvar_variation_id": str})
    t = pd.read_csv(data / "kcnq4_assay_table.csv", dtype={"clinvar_ids": str, "clinvar_other_ids": str})
    assert t.variant.nunique() == len(t) == 4085
    t = t.set_index("variant")
    assert len(records) == 593
    assert len(cv) == cv.clinvar_variation_id.nunique() == cv.clinvar_spdi.nunique() == 317
    assert set(cv.clinvar_variation_id) == {
        key for key, obj in records.items() if "missense variant" in obj["molecular_consequence_list"]}
    db = pd.read_csv(data / "dbnsfp_canonical_six_genes.csv", usecols=["gene", "key", "variant"])
    genome = db[db.gene == "KCNQ4"].set_index("key", verify_integrity=True).variant
    snv = cv[cv.clinvar_primary_snv]
    assert len(snv) == 315 and snv.variant.nunique() == 314
    for row in snv.itertuples():
        uid = row.clinvar_variation_id
        record = records[uid]
        locations = record["variation_set"][0]["variation_loc"]
        loc, = [loc for loc in locations if loc["assembly_name"] == "GRCh38"]
        ref, alt = row.clinvar_title.split(" (p.")[0][-3:].split(">")
        assert genome[f"{loc['chr']}_{loc['start']}_{ref}_{alt}"] == row.variant
        assert record["germline_classification"]["description"] == (
            "" if row.clinvar_classification == "No germline classification" else row.clinvar_classification)
    observed = set(t.index[t.clinvar.notna()])
    assert observed == set(snv.variant) == set(t.index[t.clinvar_ids.notna()])
    assert set(cv.variant) - observed == {"A18S"}
    assert t.loc["G277R", "clinvar_ids"] == "178690 | 4856816"
    assert t.loc["G277R", "clinvar"] == "Uncertain significance | Likely pathogenic"
    assert t.loc["G277R", "clinvar_plp"]
    assert t.loc[["A457V", "R538W"], "clinvar"].eq("No germline classification").all()
    assert set(t.index[t.in_panel]) == set(cv.loc[cv.clinvar_allele_in_panel, "variant"])
    assert t.in_panel.sum() == 17 and t.loc[t.in_panel, "clinvar_plp"].all()
    assert t.clinvar_plp.sum() == 32
    reduced = t[t.clinvar_plp & t.assay_class.eq("current_reduced")]
    assert len(reduced) == 30 and (reduced.co_current <= 0.77).sum() == 29
    assert set(reduced.index[reduced.co_current > 0.77]) == {"S265C"}
    gains = t[t.clinvar.notna() & t.assay_class.isin(["current_enhanced", "gating_left"])]
    assert set(gains.index) == {"S371R", "G647S"} and gains.clinvar.eq("Uncertain significance").all()

    scores = {"ESM-1b": -t.esm1b_llr, "LoGoFunc": 1 - t.logofunc_neutral,
              "AlphaMissense": t.alphamissense, "REVEL": t.revel, "CADD": t.cadd_phred,
              "MutPred2": t.mutpred2, "PrimateAI": t.primateai, "FoldX": t.FoldX_sub}
    for filename, label, excluded, n in [
        ("kcnq4_followup_auroc.csv", "no_clinvar_record", observed, 16),
        ("kcnq4_auroc.csv", "no_clinvar_any_allele", set(cv.variant), 24)
    ]:
        frame = pd.read_csv(res / filename)
        subset = frame[frame["set"] == label]
        assert len(subset) == n and not subset.duplicated(["score", "contrast"]).any()
        for row in subset.itertuples():
            a, b = row.contrast.replace("current_", "").split("_vs_")
            def values(cls):
                key = cls if cls == "normal" else "current_" + cls
                return scores[row.score][t.assay_class.eq(key) & ~t.index.isin(excluded)].dropna()
            x, y = values(a), values(b)
            assert (len(x), len(y)) == (row.n_pos, row.n_neg)
            expected = mannwhitneyu(x, y, method="asymptotic").statistic / (len(x) * len(y))
            assert np.isclose(expected, row.auroc, rtol=0, atol=1e-12)
            assert 0 <= row.lo <= row.auroc <= row.hi <= 1
    print("Verified 315 SNV joins, 314 primary protein matches, all 317 missense records, "
          "32 P/LP matches, clinical discordances, 40 exclusion AUROCs and class sizes.")


if __name__ == "__main__":
    main()
