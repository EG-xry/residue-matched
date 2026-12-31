# Reproducing the paper

This folder holds the scripts, results, tables and figures of the paper. The results, the supplementary tables and the figures are stored as reported, so nothing has to be run to read them. To recompute them, restore the inputs and run one script.

## Layout

| Folder | Contents |
|---|---|
| `analysis/` | the potassium channel analyses (`a0` to `a9`), the figures and the checks |
| `build/` | export of the tables that draw on several result files |
| `replication/` | the KCNH2 assay (`current/`) and the inputs of the KCNQ1 assay (`kcnq1/`) |
| `benchmarks/` | substitution matrix baseline, expectation from position, CARD11, glucokinase and ProteinGym |
| `data/`, `external/` | inputs |
| `results/` | numbers behind the text, as JSON and CSV |
| `supplement/` | Supplementary Tables S0 to S19 |
| `figures/` | Figures 1 to 6 and S1 to S3 |

## Which script writes what

| Item | Script | Output |
|---|---|---|
| Figures 1 to 5, S1 to S3 | `analysis/make_figures.py` (drawing code in `analysis/a4_figures.py`) | `figures/` |
| Figure 6 | `benchmarks/analysis/fig6.py` | `figures/Fig6` |
| Tables 2 to 4 | `analysis/a2_kcnq4_tests.py`, `analysis/a5_kcnq4_followup.py` | `supplement/Table_S3_kcnq4_auroc.csv` |
| Table 5 | `analysis/a9_surface.py` | `supplement/Table_S13b_surface.csv` |
| Tables S1, S4a to S4c, S5 (clinical panel, Note 1) | `analysis/a3_panel.py` | `supplement/` |
| Tables S2, S3, S6 | `build/export_tables.py --analysis-inputs` | `supplement/` |
| Table S7 | `analysis/a1_build_kcnq4_table.py` | `supplement/` |
| Table S8 | `analysis/a6_controls.py` | `supplement/` |
| Tables S9a, S9b (KCNQ1) | `analysis/a7_kcnq1.py` | `supplement/` |
| Tables S10a to S10d (KCNH2) | `replication/current/current.py`, then `build/export_tables.py` | `supplement/` |
| Table S11 | `build/export_tables.py --analysis-inputs` | `supplement/` |
| Table S12 | `analysis/a8_permutation.py` | `supplement/` |
| Tables S13a, S13b | `analysis/a9_surface.py` | `supplement/` |
| Tables S14, S15b | `benchmarks/analysis/b1_channels.py` | `benchmarks/tables/`, then `supplement/` |
| Table S15 | `benchmarks/analysis/b5_expected.py` | the same |
| Table S16 (CARD11, glucokinase) | `benchmarks/analysis/b3_increase.py` | the same |
| Tables S17 to S19 (ProteinGym) | `benchmarks/analysis/b2_proteingym.py` | the same |
| Table S0 | `build/export_tables.py --columns`, `benchmarks/analysis/b8_columns.py` | `supplement/` |

`benchmarks/analysis/collect_tables.py` copies the seven tables of `benchmarks/tables/` that the paper reports into `supplement/` under the paper's numbers. The file names in `benchmarks/tables/` are working names and do not follow the paper's numbers. Table S0 is stored as two files, `Table_S0_columns.csv` for Tables S1 to S13b and `Table_S0_additions.csv` for Tables S14 to S19; the supplementary data of the paper give them as one file. `analysis/PERMUTATION.md` and `analysis/SURFACE.md` describe the methods behind Tables S12 and S13.

## What is not in the repository

The per variant tables (S1, S2, S5, S7, S9a, S10a and S13a) and the files they are built from carry measurements and scores that other groups released under terms that do not allow redistribution. [DATA_SOURCES.md](../DATA_SOURCES.md) gives the license of each source, and `inputs_manifest.json` the SHA-256 of each file that was used. The per variant tables are published with the paper as supplementary data.

## Recomputing

Python 3.10 with the packages in `requirements.txt`.

```
pip install -r requirements.txt
python3 restore_inputs.py --download     # fetches what a script can fetch and reports the rest
sh reproduce.sh                          # every result, table and figure, then the checks
```

`restore_inputs.py` needs you for three inputs:

1. **dbNSFP 5.3.1a.** Register at https://www.dbnsfp.org/ for the academic release, set `DBNSFP_URL` to your link to `dbNSFP5.3.1a_grch38.gz`, and have `tabix` on the PATH. The script then reads only the regions of the eight genes.
2. **KCNH2 Table S1 of Ng and colleagues (2022).** The publisher blocks scripted downloads. Save the workbook by hand to `replication/current/source/Ng2022_KCNH2_TableS1.xlsx`.
3. **Score tables of the clinical panel (Note 1).** `external/panel/` holds tables from our earlier work that the panel analysis starts from. They are available from the authors. Without them, `reproduce.sh` skips the panel (`a3_panel.py`, Tables S1, S4a to S4c and S5, and Figure S2) and leaves the stored panel results in place; everything else is recomputed.

Each restored file is checked against its SHA-256. The whole run takes about ten minutes on a laptop. Results, tables and the PNG figures come out byte for byte as stored; the PDF figures differ only in their creation date.

`reproduce.sh` runs the steps for CARD11, glucokinase and the per assay ProteinGym statistics only when `PROTEINGYM_DIR` names a folder with the ProteinGym 1.3 files; without it, the stored per assay results in `benchmarks/results/` are used and Tables S17 to S19 are rebuilt from them. The ProteinGym steps add about two minutes. The folder must contain `DMS_substitutions.csv`, the archive `zero_shot_substitutions_scores.zip` (1.9 GB, from https://doi.org/10.5281/zenodo.15293562 or https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/) unpacked into `zero_shot/`, and a copy of `benchmarks/analysis/proteingym_meta/` named `meta/`.

`b1_channels.py` also writes six tables for analyses that the paper does not report; they stay in `benchmarks/tables/`.

## Checks

`sh analysis/run_checks.sh` reads the outputs and writes nothing. It repeats the KCNQ1 and KCNH2 analyses with independent code (`analysis/verify_external.py`) and tests the panel, the controls, the shuffles and the surface abundance analysis against the stored tables.
