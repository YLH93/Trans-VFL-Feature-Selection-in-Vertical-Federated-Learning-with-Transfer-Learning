# Trans-VFL Stage 3 simulation results

[Two-page report](Stage-3-results.pdf) · [Methods and equations](Methods.md) · [Full simulation archive](Stage-3-genomic.zip)

The archive contains the synthetic EHR and genomic checkpoints, per-draw and per-site tables, and the evaluation plan. To reproduce the paired checks, extract the archive and run the following command from the repository root, substituting the extraction directory for `<folder>`.

```sh
python scripts/compare_rules.py "<folder>/runs/ehr.json" "<folder>/runs/genomic.json"
```

[Summary statistics](summary.csv) · [Paired comparisons](comparisons.csv) · [Cutoff sensitivity](sensitivity.csv) · [Simulation commands](../../readme.md#run-the-studies)

## Genomic prediction and pathway recovery

Across 500 new paired simulations, the estimated genomic FDR fell by 15.81 percentage points. The new filter selected 30.68 pathways on average, including 8.32 of the 25 active pathways. It discarded 134.82 more inactive pathways but missed 11.94 more active pathways than the previous rule. Predictive concordance met the prespecified margin. Most selected pathways were still inactive.

Each genomic draw used 200 subjects, 120 for fitting, 40 for local validation and 40 for testing. The table gives means with Monte Carlo standard errors in parentheses. Concordance uses inverse censoring weights through time 5. Rates use pooled counts within each replicate. FDR averages replicate false discovery proportions.

| Genomic measure | Previous rule | Proposed rule |
|---|---:|---:|
| Concordance | 0.54378 (0.00362) | 0.54534 (0.00366) |
| FDR (%) | 88.57 (0.05) | 72.76 (0.32) |
| Sensitivity (%) | 81.06 (0.35) | 33.29 (0.44) |
| Specificity (%) | 30.14 (0.14) | 90.06 (0.09) |
| Pathways selected | 177.45 (0.34) | 30.68 (0.24) |
| Active selected | 20.27 (0.09) | 8.32 (0.11) |
| Inactive selected | 157.18 (0.32) | 22.36 (0.21) |
| Active missed | 4.73 (0.09) | 16.68 (0.11) |
| True positives expected at random | 17.71 (0.04) | 3.26 (0.03) |
| True positives above random | 2.55 (0.08) | 5.06 (0.10) |
| Sensitivity + specificity − 1 | 0.1120 (0.0038) | 0.2335 (0.0044) |
| Exact support recovery (%) | 0.00 (0.00) | 0.00 (0.00) |
| Empty selections (%) | 0.00 (0.00) | 0.00 (0.00) |

The random comparison draws the same number of pathways uniformly within each site. The revised rule identified more active pathways than this matched-size reference. The drop in sensitivity limits its usefulness for a comprehensive pathway search.

## Four prespecified genomic checks

The genomic family uses approximate one-sided simultaneous 95% lower bounds. Each bound subtracts 2.2414 paired Monte Carlo standard errors from the mean change. Each bound must exceed the stated threshold. FDR reduction uses previous minus proposed. Concordance uses proposed minus reference. All values in this table use the unit scale.

| Contrast | Paired draws | Change | MCSE | Lower bound | Threshold | Pass |
|---|---:|---:|---:|---:|---:|---:|
| FDR reduction | 500 | +0.15809 | 0.00308 | +0.15118 | 0 | Yes |
| Concordance vs previous | 500 | +0.00156 | 0.00373 | -0.00681 | -0.01 | Yes |
| Concordance vs screened | 500 | +0.00210 | 0.00384 | -0.00650 | -0.01 | Yes |
| Concordance vs additive | 500 | +0.00210 | 0.00384 | -0.00650 | -0.01 | Yes |

Concordance was 0.53951 for the dense server, 0.54324 after screening and 0.54324 after the additive rule. The estimated FDP was lower in 496 of the 500 draws. The comparison supports preservation of concordance within the working margin of 0.01. The results do not establish a predictive improvement or a clinically validated margin.

## How the cutoff changes the result

All settings used the same 500 draws with seed 202702. The primary cutoff of 1.65 was fixed before the draws. The other two settings are descriptive.

| Cutoff | Selected | True positives | False positives | FDR (%) | Sensitivity (%) | Concordance |
|---|---:|---:|---:|---:|---:|---:|
| 1.25 | 60.31 | 12.38 | 47.93 | 79.39 | 49.51 | 0.54887 |
| 1.65 primary | 30.68 | 8.32 | 22.36 | 72.76 | 33.29 | 0.54534 |
| 1.96 | 16.76 | 5.61 | 11.15 | 66.25 | 22.46 | 0.54706 |

For comparison with the historical study size, the first 100 of the 500 paired draws gave FDR 72.31% versus 88.61% previously and concordance 0.54739 versus 0.54919. These 100 draws are a subset of the main analysis.

## EHR reproducibility

We repeated the original 100 full-size simulations at seed 202701 with 100,000 subjects per draw. The EHR criterion retained its 0.05 relative squared-error budget. Every non-timing field in all 100 records matched the archived study exactly, including the per-site penalties and counts. This verifies repeatability on the same draws.

| EHR measure | Previous and repeated mean (MCSE) |
|---|---:|
| Test accuracy (%) | 92.6032 (0.0273) |
| FDR (%) | 8.296 (0.291) |
| Sensitivity (%) | 85.230 (0.183) |
| Specificity (%) | 94.782 (0.204) |
| Rows selected out of 1,000 | 372.23 (1.66) |
| Active selected out of 400 | 340.92 (0.73) |
| Inactive selected | 31.31 (1.22) |

## Interpretation and reproducibility

- The new Cox rule filters each of the five local fits by a standardized association with the first Stage 1 gradient. It then minimizes validation error against the original screened embeddings. The group-lasso screened Stage 2 server remains fixed. The score uses information from fitting outcomes. Sites receive no extra messages.
- The mean relative genomic reconstruction error rose from 0.269 to 1.296. The new ratio exceeded 0.30 in 4,999 of 5,000 site fits. The only site below the cap had an empty screen. The error is a squared ratio relative to the original teacher’s validation variation about its fitting mean. Any bound using that cap needs revision for the new predictor. The theoretical discussion in Methods.md distinguishes changes in the embedding from changes in concordance.
- Mean genomic test censoring was 36.66%. The screened server kept 66.62 of 80 coordinates on average. Sites selecting no pathways accounted for 4.38% of site fits. No entire draw yielded an empty selection.
- All 500 genomic draw seeds were separate from both development runs. We checked the v0.3 comparator on all 100 historical genomic draws. Running the archived code at commit 50ea5e5 on all 500 new draws independently reproduced the paired reference predictions, screening counts, local penalties, recovery metrics and errors. The saved pathway indices were checked against the simulated support for every setting. No screening or pruning line searches were flagged.
- Checkpoint writes resumed after a transient Windows file lock. All three genomic runs contain complete, ordered and matched replicate indices. After fitting began, the only change to the runs was a retry when saving a checkpoint. Concurrent jobs make the recorded training times unsuitable as performance benchmarks.
- The 100 EHR draws ran with the existing v0.3 implementation while the Cox changes were being developed. The final revision also reproduced the first full EHR draw independently. Both study designs use the same Stage 2 group-lasso implementation.
- The runs used Python 3.12.14, NumPy 2.3.5 and PyTorch 2.9.1+cu128, with CPU for the genomic fits and an NVIDIA GeForce RTX 5080 for EHR. OpenBLAS, MKL and OpenMP each used one thread.

[Code 1498e30](https://github.com/YLH93/Trans-VFL-Feature-Selection-in-Vertical-Federated-Learning-with-Transfer-Learning/tree/1498e300e7481e5c264d9084f2945f430df37d72) · [Evaluation plan](https://github.com/YLH93/Trans-VFL-Feature-Selection-in-Vertical-Federated-Learning-with-Transfer-Learning/blob/1498e300e7481e5c264d9084f2945f430df37d72/evaluation.md) · [Pull request](https://github.com/YLH93/Trans-VFL-Feature-Selection-in-Vertical-Federated-Learning-with-Transfer-Learning/pull/1)

## Data files

The summary and replicate CSVs cover EHR and the three genomic settings. Each genomic setting uses the same draws. Keep them paired. The sites CSV covers the two primary studies. The sensitivity table includes full and first-100 summaries. Comparisons are on the unit scale. CSV replicate and site numbers start at 1. JSON indices and the within-site pathway indices start at 0. Raw JSON checkpoints include all seeds and per-site choices.
