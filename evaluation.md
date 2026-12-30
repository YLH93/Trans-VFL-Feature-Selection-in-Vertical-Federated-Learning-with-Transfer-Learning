# Genomic Stage 3 evaluation plan for v0.4

## What is fixed before the new draws

The motivation was the high genomic false discovery rate with the v0.3
reconstruction rule. Development used the older simulations (seeds 0 and
202701), including support recovery and validation predictions. The earlier
genomic estimates therefore serve as development evidence only.

Use the local score from the **first** full-risk-set Stage 1 backward pass.
For centered fitting features X and centered embedding gradient G at a site,
the score of row j is sqrt(n−1) times the Euclidean norm of X_j'G divided
by the product of the Euclidean norm of X_j and Frobenius norm of G.
Set it to zero for a zero denominator. Keep rows with score at least **1.65**
and fitted group norm greater than 1e-6. For each site minimize the screened
validation reconstruction SSE against the original teacher across these
masked fits. Resolve ties by fewer retained rows and then larger penalty.
The score is label-informed through the existing gradient. The cutoff is a
simulation tuning choice with no nominal error-rate interpretation.

- **Genomic primary study.** Use seed 202702 and 500 independent draws of
  200 subjects each, including a descriptive first-100 summary for comparison
  with the earlier study size. The larger fixed run improves Monte Carlo
  precision for noisy concordance differences. No interim changes to settings
  or stopping based on results. Use the complete 500 for decisions.
- **Comparisons.** For each draw use identical subjects, splits, Stage 1
  training, Stage 2 screening, fixed fusion server and five Stage 3 fits.
  Compare with v0.3 (budget 0.30), the screened model before pruning and
  the manuscript additive rule. Test outcomes and simulated support are
  excluded from all fitting and tuning on the new draws.
- **Sensitivity analyses.** Separately report cutoffs 1.25 and 1.96 on
  those same draws to illustrate the trade-off with missed signals.
  These are descriptive. They cannot replace the primary cutoff.
- **EHR reproducibility.** Repeat the unchanged v0.3 EHR study with its
  original seed 202701, 100 draws of 100,000 subjects and budget 0.05.
  Compare all non-timing records to the prior run. This checks replication
  on identical draws and supplies no additional independent evidence.

## Decision criteria and reporting

Estimate FDR by the mean of per-draw FDP = FP / max(1, TP + FP). Use all
draws for the reduction in FDR (previous minus proposed). On draws with
all four test concordances defined, compute three paired differences
(proposed minus each reference) in IPCW concordance through time 5.
Use the sample SD of each paired difference divided by the square root of
the number used for its Monte Carlo SE. Form four approximate simultaneous
one-sided 95% lower bounds by subtracting the standard normal 0.9875
quantile times the corresponding SE (Bonferroni).

Require the FDR reduction bound to exceed zero and **each** concordance
bound to exceed −0.01. The margin is the same working simulation tolerance
as v0.3 and has no clinical validation. Also report sensitivity, specificity,
true and false positives, support size, empty selections, excess true
positives relative to same-size random selection by site, and fit failures.
A reduction in FDR alone does not establish accurate support recovery or
formal FDR control. Report the loss in sensitivity even if all checks pass.
Do not infer equivalence from a nonsignificant comparison.

---

## Historical v0.3 plan


The exploratory work used seed 0 from the previous studies. On these development
draws we inspected alternative row rankings, validation predictions and
simulation support recovery. We chose the ranking and two budgets before
running a separate evaluation. The new tuning settings are a proposed revision,
not the settings in the original draft.

### Fixed design

Use seed 202701 and 100 new draws for each original study design. Keep the
same data partitions, Stage 1 model, Stage 2 screen, frozen server, and five
Stage 3 group-lasso fits within each paired comparison. Compare the revised
rule with both the original additive rule and the screened model before
pruning. Only local features and local optimization state enter the new
tuning criterion. The sites receive only their Stage 2 component masks.

Use the ordered row masks described in the README. Set the relative squared
validation error limits to 0.05 for the binary EHR study and 0.30 for the
censored genomic study. The latter permits greater distortion in the small
sample where the learned embedding is less informative. Do not use test
results to revise either limit in this evaluation.

### Interpretation

- Report the paired changes in accuracy or IPCW concordance with Monte Carlo
  standard errors. As working sensitivity thresholds, allow at most 0.005
  loss in EHR accuracy and 0.01 loss in genomic concordance. These are
  engineering choices for the simulations, without clinical validation.
- For the two designs times two references, use one-sided approximate
  simultaneous 95% lower confidence bounds. Subtract the standard normal
  0.9875 quantile times the paired MCSE from each mean difference
  (Bonferroni over four comparisons). Evaluate a loss limit by checking
  whether the lower bound is above its negative.
- Report the number retained, TPR, TNR, mean false discovery proportion,
  exact recovery, and the average of TPR + TNR - 1. To distinguish targeted
  selection from deleting arbitrary rows, compare the true positive count
  with the expectation from drawing the same number uniformly within each
  site. A positive average difference indicates enrichment. Interpret this
  alongside the absolute false discovery rate.
- Inspect empty and fully retained sites, validation errors, dense fallbacks
  and line-search flags. Assess the same held-out subjects for every
  predictor and report how many replicates have evaluable predictions.
