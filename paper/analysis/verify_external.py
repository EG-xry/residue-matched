"""Independent, read-only replay of both external analyses, including bootstrap intervals.

Run python analysis/verify_external.py with NumPy, pandas and openpyxl. Optional
--h2-raw points to a directory with KCNH2_dbnsfp.tsv and KCNH2_lgf.tsv.
No analysis modules or their intermediate results are used as estimators.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "replication/kcnq1"
H = ROOT / "replication/current"
SUP = ROOT / "supplement"
HEADER = ROOT / "data/dbnsfp_header.tsv"
AA = dict(zip("Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val".split(),
              "ARNDCQEGHILKMFPSTWYV"))
SCORES = {"AlphaMissense": "alphamissense", "ESM-1b": "esm1b_neg_llr", "CADD": "cadd_phred",
          "REVEL": "revel", "MutPred2": "mutpred2", "PrimateAI": "primateai",
          "LoGoFunc": "logofunc_path"}
LG = ["neutral", "gof", "lof"]
B, SEED = 5000, 20261212


def check_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch for {path.name}")


def compare(actual, expected, keys):
    a, e = [x.set_index(keys, verify_integrity=True).sort_index() for x in (actual, expected)]
    pd.testing.assert_frame_equal(a, e, check_like=True, check_dtype=False, check_exact=False,
                                  rtol=0, atol=1e-11)


def protein(hgvs):
    m = re.fullmatch(r"p\.([A-Z][a-z]{2})([0-9]+)([A-Z][a-z]{2})", hgvs)
    if m and m[1] in AA and m[3] in AA:
        return AA[m[1]] + m[2] + AA[m[3]]
    return None


def allele_scores(db, lg, gene, tx, selected):
    """Select MANE by its flag, require the expected transcript and check LoGoFunc calls."""
    prob = {}
    with lg.open() as handle:
        for row in csv.reader(handle, delimiter="\t"):
            key = "_".join(row[:4])
            p = np.array(row[6:9], dtype=float)
            assert key == row[4].replace("-", "_") and key not in prob
            assert np.all(p >= 0) and abs(sum(p) - 1) < 1e-6
            assert LG[p.argmax()] == row[5].lower()
            prob[key] = p
    cols = HEADER.read_text().strip().split("\t")
    out = []
    with db.open() as handle:
        for r in csv.DictReader(handle, fieldnames=cols, delimiter="\t"):
            aligned = zip(*(r[k].split(";") for k in
                            ("MANE", "genename", "Ensembl_transcriptid", "HGVSp_VEP")), strict=True)
            for j, (flag, name, ident, hgvs) in enumerate(aligned):
                if (flag, name) != ("Select", gene):
                    continue
                assert ident == tx
                v = protein(hgvs)
                if v not in selected:
                    continue
                key = "_".join(r[c] for c in ["#chr", "pos(1-based)", "ref", "alt"])
                multi = [float(r[c + "_score"].split(";")[j]) for c in
                         ("AlphaMissense", "ESM1b", "REVEL", "MutPred2")]
                out.append([v, tx, key, *multi, float(r["PrimateAI_score"]), float(r["CADD_phred"]),
                            *prob.get(key, [np.nan] * 3)])
    a = pd.DataFrame(out, columns="variant enst grch38 alphamissense esm1b_llr revel mutpred2 "
                                 "primateai cadd_phred logofunc_neutral logofunc_gof logofunc_lof".split())
    assert a.grch38.is_unique
    print(gene, len(a), "alleles,", len(prob), "LoGoFunc source calls consistent with column order")
    return a


def collapse(a):
    d = a.rename(columns={f"logofunc_{k}": k for k in LG}).groupby("variant")
    s = d.mean(numeric_only=True)
    s["snvs"] = d.size()
    s["snv_keys"] = d.grch38.agg("|".join)
    s["esm1b_neg_llr"] = -s.pop("esm1b_llr")
    s["logofunc_path"] = 1 - s.neutral
    s["margin"] = s.gof - s.lof
    s["conditional"] = s.gof / (s.lof + s.gof)
    return s


def q1_data():
    hashes = json.loads((Q / "sha256.json").read_text())
    for name in ["KCNQ1Scores2_6.1.26.csv", "KCNQ1_compPred.csv", "P51787.json",
                 "DBNSFP.tsv", "LOGOFUNC.tsv"]:
        check_hash(Q / name, hashes[name])
    src = pd.read_csv(Q / "KCNQ1Scores2_6.1.26.csv")
    syn = src.loc[src.mut_type == "synon", "function_score"].dropna().tolist()
    lo, hi = [round(statistics.mean(syn) + z * statistics.stdev(syn), 3) for z in (-1.96, 1.96)]
    assert (lo, hi, len(syn), sum(x > hi for x in syn), sum(x < lo for x in syn)) == (.58, 1.391, 494, 9, 15)
    src = src[src.mut_type == "missense"]
    assert src.drugBindingTF.sum() == 112 and src.loc[src.drugBindingTF, "function_score"].isna().all()
    d = src.loc[src.function_score.notna(), ["mutation", "pos", "function_score", "function_score_sem",
                                            "peakCurrent_lit"]].rename(columns={"pos": "position"})
    seq = json.loads((Q / "P51787.json").read_text())["sequence"]["value"]
    assert all(v[0] == seq[i-1] and int(v[1:-1]) == i for v, i in zip(d.mutation, d.position))
    f = d.function_score
    assert not f.isin([.25, lo, hi]).any()
    d["assay_class"] = pd.cut(f, [-np.inf, .25, lo, hi, np.inf],
                              labels=["low", "partial", "normal", "high"]).astype(str)
    d["strict_high"] = f - 2 * d.function_score_sem > hi
    assert d.assay_class.value_counts().to_dict() == dict(normal=8010, high=339, low=1362, partial=1259)
    pred = pd.read_csv(Q / "KCNQ1_compPred.csv").set_index("mutation", verify_integrity=True)
    d["alphamissense"] = d.mutation.map(pred.alpha_missense)
    a = allele_scores(Q / "DBNSFP.tsv", Q / "LOGOFUNC.tsv", "KCNQ1", "ENST00000155840", set(d.mutation))
    d = d.join(collapse(a).rename(columns={"alphamissense": "am_db"}), on="mutation", validate="1:1")
    assert (len(d), d.position.nunique(), d.strict_high.sum(), d.alphamissense.count(),
            d.am_db.count(), d.neutral.count()) == (10970, 663, 109, 10957, 3554, 3554)
    assert set(a.variant) == set(d.loc[d.snvs.notna(), "mutation"]) and len(a) == 3910
    assert d.loc[d.mutation == "P53A", "neutral"].item() == .4825520016999188
    assert d.loc[d.alphamissense.isna(), "position"].eq(1).all()
    snv = d[d.snvs.notna()]
    assert snv.position.nunique() == 662 and snv[list(SCORES.values())].notna().all().all()
    assert snv.assay_class.value_counts().to_dict() == dict(low=391, partial=392, high=95, normal=2676)
    calls = snv[LG].idxmax(axis=1)
    assert calls[snv.assay_class == "high"].value_counts().to_dict() == dict(gof=51, lof=22, neutral=22)
    np.testing.assert_allclose(d.alphamissense[d.am_db.notna()], d.am_db.dropna(), rtol=0, atol=1e-12)
    compare(pd.read_csv(SUP / "Table_S9a_kcnq1.csv").rename(columns=lambda c: c.removeprefix("q1_")),
            d, "mutation")
    print("KCNQ1 variant records verified,", d.peakCurrent_lit.count(), "paired peaks, Spearman",
          d[["peakCurrent_lit", "function_score"]].dropna().rank().corr().iloc[0, 1])
    return d


def xlsx(path, sheet):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(book[sheet].values)
    finally:
        book.close()


def h2_data(cache):
    src = H / "source"
    base = src / "Ng2022_KCNH2_TableS1.xlsx"
    hashes = json.loads((src / "sources.json").read_text())["sha256"]
    allele_file = src / "KCNH2_alleles.csv"
    for path in [base, allele_file, HEADER]:
        check_hash(path, hashes[path.name])
    rows = xlsx(base, "Table S1")
    assert str(rows[2][8]).strip() == "-50mV" and rows[3][8] == "Current density"
    data = [[r[1], protein(r[1]), r[2], *r[8:12]] for r in rows[4:] if isinstance(r[0], int)]
    d = pd.DataFrame(data, columns="hgvs_protein variant n_cells current deactivation inactivation dv".split())
    for col in ["deactivation", "inactivation", "dv"]:
        d[col] = pd.to_numeric(d[col].mask(d[col] == "X"))
    d["position"] = d.variant.str[1:-1].astype(int)
    assert len(d) == 458 and set(d.position) == set(range(27, 104))
    assert (sum(d.current < .32), sum(d.current <= .61), sum(d.current > .61)) == (126, 190, 268)
    a = pd.read_csv(allele_file)
    db, lg = cache / "KCNH2_dbnsfp.tsv", cache / "KCNH2_lgf.tsv"
    if db.exists() and lg.exists():
        for path in (db, lg):
            check_hash(path, hashes[path.name])
        raw = allele_scores(db, lg, "KCNH2", "ENST00000262186", set(d.variant))
        compare(a, raw, "grch38")
        a = raw
    else:
        print("KCNH2 raw slices unavailable. Checking frozen allele file only.")
    assert len(a) == a.grch38.nunique() == 501 and set(a.variant) == set(d.variant)
    assert set(a.enst) == {"ENST00000262186"} and not a.isna().any().any()
    d = d.join(collapse(a), on="variant", validate="1:1")
    d["current_bin"] = h2_labels(d, "sqrt_2sd", (.6084, 1.4884))
    d["logofunc_call"] = d[LG].idxmax(axis=1)
    assert d.loc[d.current == 1.4884, "current_bin"].tolist() == ["reference", "reference"]
    assert d.loc[d.current_bin == "high", "logofunc_call"].eq("lof").all()
    assert d.logofunc_call.value_counts().to_dict() == dict(lof=453, neutral=5)
    view = d.drop(columns=["logofunc_path", "margin", "conditional", "snv_keys"])
    view["esm1b_llr"] = -view.pop("esm1b_neg_llr")
    view = view.rename(columns={"snvs": "n_snv", **{k: "logofunc_" + k for k in LG}})
    compare(pd.read_csv(H / "kcnh2_variants.csv"), view, "variant")
    print("KCNH2 variant records verified")
    print(pd.crosstab(d.current_bin, d.logofunc_call))
    return d


def h2_limits():
    book = H / "source/Thomson2024.xlsx"
    summary = json.loads((H / "summary.json").read_text())
    check_hash(book, summary["thomson_sha256"])
    t = xlsx(book, "Table S3_Patch_Clamp_data")
    assert "sqrt" in t[3][2]
    obs = [float(r[2].split("[")[0]) for r in t[4:34]]
    bounds = [(statistics.mean(obs) + z * statistics.stdev(obs)) ** 2 for z in (-2, 2)]
    j = [round((1 + z * .11) ** 2, 4) for z in (-2, 2)]
    limits = dict(sqrt_2sd=j, thomson_2sd=bounds, emerge=(.75, 1.25), linear=(.61, 1.39),
                  reciprocal=(.61, 1 / .61), min30cells=j, ng_loss=(.61, np.inf))
    for rule, values in limits.items():
        np.testing.assert_allclose(values, [x if x is not None else np.inf for x in summary["bounds"][rule]])
    return limits


def h2_labels(d, rule, limits):
    lo, hi = limits
    labels = np.full(len(d), "reference", dtype=object)
    labels[d.current <= lo if rule == "ng_loss" else d.current < lo] = "low"
    labels[d.current > hi] = "high"
    if rule == "min30cells":
        labels[d.n_cells < 30] = "exclude"
    return labels


class Ranks:
    """Independent rank counts. Entry zero has one copy of each residue."""

    def __init__(self, frame, h2=False):
        self.frame = frame
        ids, self.site = np.unique(frame.position, return_inverse=True)
        n = len(ids)
        rng = np.random.default_rng(SEED)
        if h2:
            w = rng.multinomial(n, [1/n] * n, size=B)
        else:
            w = [np.bincount(draw, minlength=n) for draw in rng.integers(n, size=(B, n))]
        self.w = np.vstack((np.ones(n), w))

    def measure(self, column, a, b, scope, common=None):
        scores = self.frame[column].to_numpy()
        a, b = a & np.isfinite(scores), b & np.isfinite(scores)
        assert not (a & b).any()
        sa, sb = set(self.site[a]), set(self.site[b])
        chosen = sa | sb if scope == "pooled" else sa & sb
        if common is not None:
            assert common <= chosen
            chosen = common
        keep = np.isin(self.site, list(chosen))
        a, b = a & keep, b & keep
        x, y = scores[a], scores[b]
        i, j = self.site[a], self.site[b]
        with np.errstate(invalid="ignore"):
            if scope in ("pooled", "eligible"):
                # Prefix counts of sorted controls include multiplicity in each draw.
                order = np.argsort(y)
                left = np.searchsorted(y[order], x, "left")
                right = np.searchsorted(y[order], x, "right")
                auc = np.empty(B + 1)
                for k in range(0, B + 1, 256):
                    w = self.w[k:k + 256]
                    pref = np.zeros((len(w), len(j) + 1))
                    np.cumsum(w[:, j[order]], axis=1, out=pref[:, 1:])
                    mid = (pref[:, left] + pref[:, right]) / 2
                    wx = w[:, i]
                    auc[k:k + len(w)] = (mid * wx).sum(1) / (pref[:, -1] * wx.sum(1))
                pairs = len(x) * len(y)
            else:
                # Enumerate all within-site comparisons, counting ties as half.
                wins, totals = np.zeros((2, self.w.shape[1]))
                pairs = 0
                for site in chosen:
                    xx, yy = x[i == site], y[j == site]
                    pairs += len(xx) * len(yy)
                    concord = .5 + .5 * np.sign(np.subtract.outer(xx, yy))
                    divisor = concord.size if scope == "common" else (1 + len(xx) + len(yy))
                    wins[site] = concord.sum() / divisor
                    totals[site] = concord.size / divisor
                auc = (self.w @ wins) / (self.w @ totals)
        return auc, dict(n_pos=len(x), n_neg=len(y), residues=len(chosen), pairs=pairs)


def stats(v, name):
    finite = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {name: v[0], "lo": lo, "hi": hi, "valid_bootstraps": len(finite)}


def q1_bench(data):
    rows = []
    for cohort, d in [("snv", data[data.snvs.notna()]), ("all", data)]:
        r = Ranks(d)
        cl = d.assay_class.to_numpy()
        high, ref, partial = cl == "high", cl == "normal", cl == "partial"
        low = partial | (cl == "low")
        common = set(r.site[low]) & set(r.site[high]) & set(r.site[ref])
        scores = SCORES if cohort == "snv" else {"AlphaMissense": "alphamissense"}

        def record(name, contrast, scope, v, counts):
            row = dict(q1_set=cohort, q1_comparison=scope, q1_contrast=contrast, q1_score=name,
                       n_sites=counts["residues"], **stats(v, "q1_estimate"))
            if scope != "common":
                row.update(n_pos=counts["n_pos"], n_neg=counts["n_neg"])
            rows.append(row)

        for name, col in scores.items():
            for scope in ("pooled", "within", "eligible"):
                first, counts = r.measure(col, low, ref, scope)
                record(name, "low_normal", scope, first, counts)
                second, counts = r.measure(col, high, ref, scope)
                record(name, "high_normal", scope, second, counts)
                rows.append(dict(q1_set=cohort, q1_comparison=scope, q1_contrast="low_minus_high",
                                 q1_score=name, **stats(first - second, "q1_estimate")))
            first, counts = r.measure(col, low, ref, "common", common)
            second, _ = r.measure(col, high, ref, "common", common)
            record(name, "low_minus_high", "common", first - second, counts)
        if cohort == "all":
            for scope in ("pooled", "within"):
                record("AlphaMissense", "high_normal", "strict_" + scope,
                       *r.measure("alphamissense", d.strict_high.to_numpy(), ref, scope))
        extra = {key: key for key in ["neutral", "gof", "margin", "conditional"]} if cohort == "snv" else {}
        for contrast, b in [("high_low", low), ("high_partial", partial)]:
            for scope in ("pooled", "within"):
                res = {}
                for name, col in {**scores, **extra}.items():
                    res[name], counts = r.measure(col, high, b, scope)
                    record(name, contrast, scope, res[name], counts)
                if extra:
                    record("margin_minus_neutral", contrast, scope, res["margin"] - res["neutral"], counts)
    expected = pd.DataFrame(rows).rename(columns={"valid_bootstraps": "n_boot"})
    compare(pd.read_csv(SUP / "Table_S9b_kcnq1_auroc.csv"), expected,
            ["q1_set", "q1_comparison", "q1_contrast", "q1_score"])
    print("KCNQ1", len(rows), "AUROCs and differences verified, including CIs and bootstrap counts")


def h2_bench(d):
    r = Ranks(d, h2=True)
    rows, paired, support = [], [], []
    primary = {}
    for rule, bounds in h2_limits().items():
        label = h2_labels(d, rule, bounds)
        high, low, ref = [label == key for key in ("high", "low", "reference")]
        a, b, c = [set(r.site[mask]) for mask in (high, low, ref)]
        common = a & b & c
        support.append(dict(rule=rule, high=sum(high), low=sum(low), reference=sum(ref), high_sites=len(a),
                            low_sites=len(b), ref_sites=len(c), high_ref_sites=len(a & c),
                            low_ref_sites=len(b & c), high_low_sites=len(a & b), all_three_sites=len(common)))
        contrasts = {"low_vs_reference": (low, ref)}
        if rule != "ng_loss":
            contrasts.update(high_vs_reference=(high, ref), high_vs_low=(high, low))
        if rule == "sqrt_2sd":
            contrasts["high_vs_partial_low"] = high, low & (d.current.to_numpy() >= .32)
        for contrast, (case, control) in contrasts.items():
            methods = SCORES.copy()
            scopes = {"pooled": "pooled", "within_residue": "within"}
            if contrast.endswith("low"):
                for col in ["margin", "neutral", "conditional"]:
                    methods["LoGoFunc " + col] = col
            elif rule == "sqrt_2sd":
                scopes.update(eligible_pool="eligible", common_sites_equal="common")
            for scope, style in scopes.items():
                for name, col in methods.items():
                    v, counts = r.measure(col, case, control, style, common if style == "common" else None)
                    rows.append(dict(rule=rule, scope=scope, score=name, contrast=contrast,
                                     **counts, **stats(v, "auroc")))
                    if rule == "sqrt_2sd":
                        primary[scope, name, contrast] = v
    for (scope, name, contrast), first in primary.items():
        if contrast == "low_vs_reference":
            what, other, other_c = "low_minus_high_detection", name, "high_vs_reference"
        elif name == "LoGoFunc margin":
            what, other, other_c = "margin_minus_neutral", "LoGoFunc neutral", contrast
        else:
            continue
        second = primary[scope, other, other_c]
        paired.append(dict(comparison=what, scope=scope, score_a=name, score_b=other, contrast_a=contrast,
                           contrast_b=other_c, auc_a=first[0], auc_b=second[0], **stats(first-second, "difference")))
    compare(pd.read_csv(H / "support.csv"), pd.DataFrame(support), "rule")
    compare(pd.read_csv(H / "kcnh2_auroc.csv"), pd.DataFrame(rows), ["rule", "scope", "score", "contrast"])
    compare(pd.read_csv(H / "kcnh2_differences.csv"), pd.DataFrame(paired),
            ["comparison", "scope", "score_a", "contrast_a"])
    print("KCNH2", len(rows), "AUROCs,", len(paired), "paired differences and", len(support),
          "support rows verified, including CIs and bootstrap counts")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h2-raw", type=Path)
    args = parser.parse_args()
    if args.h2_raw is not None:
        for name in ("KCNH2_dbnsfp.tsv", "KCNH2_lgf.tsv"):
            if not (args.h2_raw / name).is_file():
                parser.error(f"Missing {args.h2_raw / name}")
    h2_bench(h2_data(args.h2_raw or H / "onetime"))
    q1_bench(q1_data())
