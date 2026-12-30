# Data sources and licences

Every file in this repository that holds data from another group is listed here with the terms under which that group released it. We read each licence at its source on 30 December 2026. A file is in the repository only when its source states a licence that allows redistribution; free download access was not taken as permission.

| Source | Licence as stated by the source | Where we read it | In this repository |
|---|---|---|---|
| KCNQ4 functional assay (Zheng et al. 2022, Genome Research) (doi:10.1101/gr.276562.122) | Article CC BY-NC 4.0; no separate licence on the supplemental data set | https://pmc.ncbi.nlm.nih.gov/articles/PMC9435748/ | no |
| KCNH2 current and trafficking, Table S1 (Ng et al. 2022, Am J Hum Genet) (doi:10.1016/j.ajhg.2022.05.003) | Elsevier user license (no redistribution) | https://www.cell.com/ajhg/fulltext/S0002-9297(22)00209-9 | no |
| KCNH2 benign controls, supplemental tables (Thomson et al. 2024, HGG Advances) (doi:10.1016/j.xhgg.2024.100270) | Article CC BY-NC-ND 4.0; no separate licence on the tables | https://pmc.ncbi.nlm.nih.gov/articles/PMC10840334/ | no |
| KCNQ1 variant effect maps (Harvey et al. 2026, Circulation; GitHub GlazerLab/KCNQ1_MAVE) (doi:10.1161/CIRCULATIONAHA.126.080900) | Repository has no licence file | https://github.com/GlazerLab/KCNQ1_MAVE | no |
| Predicted stability changes (Gerasimavicius et al. 2023, Protein Science) (doi:10.1002/pro.4688; doi:10.17605/OSF.IO/ZTV8A) | Article CC BY 4.0; no licence set on the OSF data set | https://osf.io/ztv8a/ | no |
| dbNSFP 5.3.1a, academic release (ESM-1b, REVEL, CADD, MutPred2, PrimateAI) (https://www.dbnsfp.org/) | CC BY-NC-ND 4.0 with registration; component scores keep their own terms | https://www.dbnsfp.org/license/ | no |
| AlphaMissense scores for KCNQ4 from the AlphaFold Protein Structure Database (doi:10.1126/science.adg7492; doi:10.1093/nar/gkab1061) | CC BY 4.0 | https://alphafold.ebi.ac.uk/ and https://github.com/google-deepmind/alphamissense | yes |
| LoGoFunc genome wide predictions (Stein et al. 2023, Genome Medicine) (doi:10.5281/zenodo.10126185; doi:10.1186/s13073-023-01261-9) | CC BY 4.0 | https://zenodo.org/records/10126185 | yes |
| ClinVar records through NCBI E-utilities (doi:10.1093/nar/gkx1153) | No restriction from NCBI; attribution requested | https://www.ncbi.nlm.nih.gov/clinvar/docs/maintenance_use/ | yes |
| UniProt entries P56696 (KCNQ4) and P51787 (KCNQ1) (https://www.uniprot.org/) | CC BY 4.0 | https://www.uniprot.org/help/license | yes |
| ProteinGym 1.3: assay list, model list and published leaderboards (doi:10.52202/075280-2810; doi:10.5281/zenodo.15293562) | MIT | https://github.com/OATML-Markslab/ProteinGym | yes |
| Per variant tables built for this paper from the sources above (this repository) | Each column keeps the terms of its source | n/a | no |
| Clinical panel of six ion channel genes: variant lists and score tables from the authors' earlier work (Supplementary Note 1 of the paper) | Each column keeps the terms of its source | n/a | no |

## Files

`paper/inputs_manifest.json` lists every such file with its size, SHA-256, source and the way `paper/restore_inputs.py` brings it back when it is not in the repository.

| File | Source | In this repository | How it is restored |
|---|---|---|---|
| `paper/benchmarks/analysis/proteingym_meta/DMS_substitutions.csv` | proteingym | yes |  |
| `paper/benchmarks/analysis/proteingym_meta/config.json` | proteingym | yes |  |
| `paper/benchmarks/analysis/proteingym_meta/proteingym_constants.json` | proteingym | yes |  |
| `paper/benchmarks/analysis/proteingym_meta/published_auc.csv` | proteingym | yes |  |
| `paper/benchmarks/analysis/proteingym_meta/published_spearman.csv` | proteingym | yes |  |
| `paper/data/P56696_uniprot.json` | uniprot | yes |  |
| `paper/data/clinvar_kcnq4_esearch_2026-12-12.json` | clinvar | yes |  |
| `paper/data/clinvar_kcnq4_esummary_2026-12-12.json.gz` | clinvar | yes |  |
| `paper/data/clinvar_panel_esummary_2026-12-08.json` | clinvar | yes |  |
| `paper/data/dbnsfp_PIEZO1.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/dbnsfp_PIEZO2.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/dbnsfp_PKD2.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/dbnsfp_TRPC6.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/dbnsfp_TRPV4.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/dbnsfp_canonical_six_genes.csv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/dbnsfp_header.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/kcnq4_assay_table.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/data/kcnq4_dbnsfp_region.tsv` | dbnsfp | no | written by `analysis/a0_scores.py` |
| `paper/data/kcnq4_logofunc_region.tsv` | logofunc | yes |  |
| `paper/data/kcnq4_synonymous_controls.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/external/alphafold_db/AF-P56696-F1-aa-substitutions.csv` | alphamissense | yes |  |
| `paper/external/gerasimavicius2023/kcnq4_subset.csv` | gerasimavicius2023 | no | downloaded from OSF, KCNQ4 rows kept |
| `paper/external/panel/expanded_mechanism_panel.csv` | panel | no | from the authors |
| `paper/external/panel/logofunc_table_s7_cutoffs.csv` | logofunc | yes |  |
| `paper/external/panel/per_gene/KCNQ4_benchmark_joined_all_methods.csv` | panel | no | from the authors |
| `paper/external/panel/per_gene/PIEZO1_benchmark_joined_all_methods.csv` | panel | no | from the authors |
| `paper/external/panel/per_gene/PIEZO2_benchmark_joined_all_methods.csv` | panel | no | from the authors |
| `paper/external/panel/per_gene/PKD2_benchmark_joined_all_methods.csv` | panel | no | from the authors |
| `paper/external/panel/per_gene/TRPC6_benchmark_joined_all_methods.csv` | panel | no | from the authors |
| `paper/external/panel/per_gene/TRPV4_benchmark_joined_all_methods.csv` | panel | no | from the authors |
| `paper/external/panel/s2_variant_mapping.csv` | panel | no | from the authors |
| `paper/external/panel/s4_ddg_matrix.csv` | panel | no | from the authors |
| `paper/external/panel/task6_mechanism_panel.csv` | panel | no | from the authors |
| `paper/external/zheng2022/KCNQ4_DMS.xlsx` | zheng2022 | no | downloaded from the source |
| `paper/replication/current/kcnh2_variants.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/replication/current/source/KCNH2_alleles.csv` | dbnsfp | no | written by `replication/current/prepare.py` |
| `paper/replication/current/source/Ng2022_KCNH2_TableS1.xlsx` | ng2022 | no | saved by hand from the article page |
| `paper/replication/current/source/Thomson2024.xlsx` | thomson2024 | no | downloaded from the source |
| `paper/replication/kcnq1/DBNSFP.tsv` | dbnsfp | no | sliced from your own dbNSFP copy |
| `paper/replication/kcnq1/KCNQ1Scores2_6.1.26.csv` | kcnq1 | no | downloaded from the source |
| `paper/replication/kcnq1/KCNQ1_compPred.csv` | kcnq1 | no | downloaded from the source |
| `paper/replication/kcnq1/LOGOFUNC.tsv` | logofunc | yes |  |
| `paper/replication/kcnq1/P51787.json` | uniprot | yes |  |
| `paper/results/kcnq4_clinvar_by_class.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/results/panel_clinvar_status_in_dbnsfp.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S10a_kcnh2_variants.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S13a_surface_variants.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S1_panel_variants.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S2_kcnq4_assay_variants.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S5_benign_variants.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S7_clinvar_alleles.csv` | authors | no | written by `paper/reproduce.sh` |
| `paper/supplement/Table_S9a_kcnq1.csv` | authors | no | written by `paper/reproduce.sh` |
