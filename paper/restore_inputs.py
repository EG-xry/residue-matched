#!/usr/bin/env python3
"""Report on, and fetch, the inputs that are not in this repository.

    python3 restore_inputs.py                 status of every input
    python3 restore_inputs.py --download      fetch what a script can fetch, then report
    python3 restore_inputs.py --check         exit with an error if an input is missing

Some inputs carry no licence that allows us to redistribute them (DATA_SOURCES.md), so
they are fetched from their sources. Every file is checked against the SHA-256 in
inputs_manifest.json, which records the files used for the paper.

Three steps need you:
  dbNSFP    register at https://www.dbnsfp.org/ and set DBNSFP_URL to your link to
            dbNSFP5.3.1a_grch38.gz; `tabix` (htslib) must be on the PATH
  Ng 2022   the publisher blocks scripted downloads; save Table S1 by hand (the path and
            the article are printed in the report)
  panel     the score tables of the clinical panel (Note 1) come from the authors
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MANIFEST = json.loads((HERE / "inputs_manifest.json").read_text())
AGENT = {"User-Agent": "restore_inputs.py (Python urllib)"}
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
         "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
         "TYR": "Y", "VAL": "V"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def state(entry) -> str:
    path = REPO / entry["path"]
    if not path.is_file():
        return "missing"
    return "ok" if sha256(path) == entry["sha256"] else "differs"


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=600) as response:
        return response.read()


def kcnq4_stability_subset(table: bytes) -> bytes:
    """The KCNQ4 rows of the published stability table, in sequence order, with the substitution in three columns."""
    rows = csv.reader(io.StringIO(table.decode("utf-8"), newline=""))
    header = next(rows)
    uid, variant = header.index("Uniprot_ID"), header.index("Uniprot_variant")
    wild, pos, mut = header.index("Wildtype"), header.index("Uniprot_pos"), header.index("Mutation")
    kept = [[row[variant], THREE[row[wild]], row[pos], THREE[row[mut]]] + row[variant + 1:]
            for row in rows if row[uid] == "P56696"]
    kept.sort(key=lambda row: (int(row[2]), row[3]))
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow([header[variant], "wt", "pos", "mt"] + header[variant + 1:])
    writer.writerows(kept)
    return out.getvalue().encode("utf-8")


def fetch(entry) -> str:
    path, how = REPO / entry["path"], entry["how"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if how == "url":
        path.write_bytes(get(entry["url"]))
    elif how == "osf_subset":
        table = get(entry["url"])
        if hashlib.sha256(table).hexdigest() != entry["table_sha256"]:
            return "the published table differs from the one used for the paper"
        path.write_bytes(kcnq4_stability_subset(table))
    elif how == "dbnsfp":
        url = os.environ.get("DBNSFP_URL", "")
        if not url:
            return "set DBNSFP_URL"
        with open(path, "wb") as fh:
            subprocess.run(["tabix", url, entry["region"]], cwd=HERE / "external", stdout=fh, check=True, timeout=1800)
    elif how == "script":
        if entry["path"].split("/")[-1].startswith(("dbnsfp_", "kcnq4_dbnsfp", "KCNH2_alleles")) and not os.environ.get("DBNSFP_URL"):
            return "set DBNSFP_URL"
        return f"run {entry['run']}"
    elif how == "manual":
        return entry["note"]
    elif how == "pipeline":
        return "written by reproduce.sh"
    else:
        return "from the authors"
    return state(entry)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    (HERE / "external").mkdir(exist_ok=True)
    scripts, problems = [], 0
    for entry in MANIFEST["files"]:
        now = state(entry)
        note = ""
        if now != "ok" and args.download and entry["how"] in ("url", "osf_subset", "dbnsfp"):
            note = fetch(entry)
            now = state(entry)
        elif now != "ok":
            note = fetch(entry) if entry["how"] in ("script", "manual", "pipeline", "none") else f"run with --download ({entry['how']})"
        if now != "ok" and entry["how"] == "script" and entry["run"] not in scripts:
            scripts.append(entry["run"])
        if now != "ok" and entry["how"] not in ("pipeline", "none"):
            problems += 1
        print(f"{now:8} {entry['tier']}  {entry['path']}" + (f"   <- {note}" if note and now != "ok" else ""))
    if args.download and os.environ.get("DBNSFP_URL"):
        ng = next(e for e in MANIFEST["files"] if e["path"].endswith("Ng2022_KCNH2_TableS1.xlsx"))
        for run in scripts:
            if run.endswith("prepare.py") and state(ng) != "ok":
                print(f"\nnot running {run}: it needs the workbook of Ng and colleagues first")
                continue
            print(f"\nrunning {run}")
            subprocess.run([sys.executable, str(HERE / run)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        if scripts:
            problems = sum(state(e) != "ok" and e["how"] not in ("pipeline", "none") for e in MANIFEST["files"])
    print(f"\n{problems} input(s) still to restore" if problems else "\nevery input is in place")
    return 1 if (args.check and problems) else 0


if __name__ == "__main__":
    sys.exit(main())
