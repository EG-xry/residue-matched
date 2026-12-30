"""KCNQ4 allele audit. The 12 December gene search is independent of the clinical panel.

Normal builds read frozen ESearch and ESummary files offline. To obtain a new
snapshot without altering the current one, run this script with a new directory
as its only argument. Review the new annotations before updating SNAPSHOT.
"""
from __future__ import annotations

import datetime
import gzip
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

SNAPSHOT = "2026-12-12"
QUERY = "KCNQ4[gene]"
PLP = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
NO_CLASS = "No germline classification"
TITLE = re.compile(r"NM_004700\.4\(KCNQ4\):c\.[^ ]+ \((p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2})\)")
BASE = Path(__file__).resolve().parent.parent


def fetch(folder):
    """Download every ID from one gene query, with an audit of response completeness."""
    def call(endpoint, **params):
        query = urlencode(dict(db="clinvar", retmode="json", **params), safe=",")
        time.sleep(0.5)
        with urlopen(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{endpoint}.fcgi?{query}",
                     timeout=60) as response:
            return json.load(response)

    when = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    folder.mkdir(parents=True, exist_ok=False)
    search = call("esearch", term=QUERY, retmax=10000)
    result = search["esearchresult"]
    ids = result["idlist"]
    if not ids or len(ids) != len(set(ids)) or len(ids) != int(result["count"]):
        raise ValueError("Empty, partial or duplicate KCNQ4 ESearch results")
    records = {}
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        summary = call("esummary", id=",".join(batch))["result"]
        if set(summary["uids"]) != set(batch):
            raise ValueError("Incomplete ESummary batch")
        records.update({uid: summary[uid] for uid in batch})
    (folder / f"clinvar_kcnq4_esearch_{when}.json").write_text(json.dumps(search))
    with gzip.open(folder / f"clinvar_kcnq4_esummary_{when}.json.gz", "wt") as f:
        json.dump(records, f)


def annotate(t, db, panel, one_letter):
    """Match the MANE protein consequence and independently check each GRCh38 SNV.

    Preserve one row per variation ID in S7. Only SNVs determine the S2
    classification fields. Non-SNV records are used in a separate sensitivity.
    """
    search = json.loads((BASE / "data" / f"clinvar_kcnq4_esearch_{SNAPSHOT}.json").read_text())["esearchresult"]
    with gzip.open(BASE / "data" / f"clinvar_kcnq4_esummary_{SNAPSHOT}.json.gz", "rt") as f:
        records = json.load(f)
    ids = search["idlist"]
    if (search["querytranslation"] != QUERY or len(records) != len(ids) or
            len(ids) != int(search["count"]) or set(ids) != set(records)):
        raise ValueError("Snapshot and full gene query do not agree")
    if not t.variant.is_unique:
        raise ValueError("Expected one assay row per substitution")
    variants = set(t.variant)
    genome = db.set_index(["chrom", "pos", "ref", "alt"], verify_integrity=True).variant.to_dict()
    panel_ids = dict(zip(panel.id, panel.protein_change))
    rows = []
    for uid in ids:
        obj = records[uid]
        hit = TITLE.fullmatch(obj["title"])
        missense = "missense variant" in obj["molecular_consequence_list"]
        variant = one_letter(hit[1]) if hit else None
        if bool(variant) != missense:
            raise ValueError(f"Review MANE annotation or consequence for ClinVar {uid}")
        if not missense:
            continue
        if obj["uid"] != uid or variant not in variants or len(obj["variation_set"]) != 1:
            raise ValueError(f"Unexpected record or unmatched protein for ClinVar {uid}")
        allele = obj["variation_set"][0]
        spdi = allele["canonical_spdi"]
        accession, offset, ref, alt = spdi.split(":")
        # SPDI starts at a zero-based interbase coordinate. dbNSFP uses one-based positions.
        pos = int(offset) + 1
        snv = obj["obj_type"] == "single nucleotide variant"
        if accession != "NC_000001.11" or snv != (len(ref) == len(alt) == 1):
            raise ValueError(f"Unexpected genome build or allele type for ClinVar {uid}")
        if snv and genome.get(("1", pos, ref, alt)) != variant:
            raise ValueError(f"ClinVar {uid} disagrees with ENST00000347132 at {spdi}")
        cl = obj["germline_classification"]
        label = cl["description"] or NO_CLASS
        rows.append({
            "variant": variant, "clinvar_variation_id": uid, "clinvar_vcv": obj["accession_version"],
            "clinvar_title": obj["title"], "clinvar_spdi": spdi, "clinvar_allele_type": obj["obj_type"],
            "clinvar_primary_snv": snv, "clinvar_classification": label,
            "clinvar_review_status": cl["review_status"],
            "clinvar_conditions": " | ".join(tr["trait_name"] for tr in cl["trait_set"]),
            "clinvar_allele_plp": label in PLP, "clinvar_allele_in_panel": uid in panel_ids,
            "clinvar_retrieved": SNAPSHOT,
        })
    cv = pd.DataFrame(rows)
    cv = cv.merge(t[["variant", "position", "assay_class", "current", "co_current", "dv"]],
                  on="variant", validate="many_to_one").sort_values(["position", "variant", "clinvar_variation_id"])
    snvs = cv[cv.clinvar_primary_snv]
    historical = snvs[snvs.clinvar_allele_in_panel]
    if dict(zip(historical.clinvar_variation_id, historical.variant)) != panel_ids:
        raise ValueError("Historical KCNQ4 panel allele(s) missing or mismatched in gene query")
    # Keep IDs and labels in the same order. Never overwrite one allele with another.
    grouped = snvs.groupby("variant")
    other = cv[~cv.clinvar_primary_snv].groupby("variant")
    t["clinvar_ids"] = t.variant.map(grouped.clinvar_variation_id.agg(" | ".join))
    t["clinvar_other_ids"] = t.variant.map(other.clinvar_variation_id.agg(" | ".join))
    t["clinvar"] = t.variant.map(grouped.clinvar_classification.agg(" | ".join))
    t["clinvar_plp"] = t.variant.isin(snvs.loc[snvs.clinvar_allele_plp, "variant"])
    t["in_panel"] = t.variant.isin(historical.variant)
    (BASE / "supplement").mkdir(exist_ok=True)
    cv.to_csv(BASE / "supplement" / "Table_S7_clinvar_alleles.csv", index=False)
    return {
        "query": QUERY, "retrieved": SNAPSHOT, "all_records": len(records), "missense_records": len(cv),
        "snv_records": len(snvs), "snv_substitutions": snvs.variant.nunique(),
        "snv_without_germline_classification": int(snvs.clinvar_classification.eq(NO_CLASS).sum()),
        "snv_plp_records": int(snvs.clinvar_allele_plp.sum()), "snv_any_plp": int(t.clinvar_plp.sum()),
        "snv_all_alleles_plp": int(grouped.clinvar_allele_plp.all().sum()),
        "any_allele_substitutions": cv.variant.nunique(),
        "multi_snv_substitutions": grouped.size().loc[lambda x: x > 1].index.tolist(),
        "non_snv_only_substitutions": sorted(set(cv.variant) - set(snvs.variant)),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    fetch(parser.parse_args().new_directory)
