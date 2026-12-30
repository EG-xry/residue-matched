"""Copy the four offline KCNH2 outputs to the manuscript supplement."""
import csv
import json
from pathlib import Path

TABLES = {
    "kcnh2_variants.csv": "Table_S10a_kcnh2_variants.csv",
    "kcnh2_auroc.csv": "Table_S10b_kcnh2_auroc.csv",
    "kcnh2_differences.csv": "Table_S10c_kcnh2_differences.csv",
    "support.csv": "Table_S10d_kcnh2_support.csv",
}


def export(base):
    """Copy already computed data verbatim, adding h2_ to each header field."""
    base = Path(base)
    source = base / "replication" / "current"
    target = base / "supplement"
    dictionary = json.loads(Path(__file__).with_name("h2_columns.json").read_text())
    headers = {}
    for name in TABLES:
        with (source / name).open(newline="") as file:
            headers[name] = ["h2_" + col for col in next(csv.reader(file))]
    names = {col for header in headers.values() for col in header}
    if names != set(dictionary):
        raise ValueError("KCNH2 columns disagree with dictionary " + str(sorted(names ^ set(dictionary))))
    target.mkdir(exist_ok=True)
    for name, file in TABLES.items():
        with (source / name).open(newline="") as data, (target / file).open("w", newline="") as out:
            next(data)
            csv.writer(out, lineterminator="\n").writerow(headers[name])
            out.writelines(data)
