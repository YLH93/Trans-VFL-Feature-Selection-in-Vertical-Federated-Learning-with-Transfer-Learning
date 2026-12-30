# Paired evaluation of the revised Stage 3 rule

The exploratory work used seed 0 from the previous studies. On these development
draws we inspected alternative row rankings, validation predictions and
simulation support recovery. We chose the ranking and two budgets before
running a separate evaluation. The new tuning settings are a proposed revision,
not the settings in the original draft.

## Fixed design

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

## Interpretation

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
