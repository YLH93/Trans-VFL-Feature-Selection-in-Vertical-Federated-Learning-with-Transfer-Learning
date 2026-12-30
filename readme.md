# Trans-VFL

Version 0.4.0 revises local selection for right-censored genomic data in
Section 4.2. It filters weak pathways using a site-local summary of the
first Cox training gradient, then chooses the penalty on local validation
features. The EHR study in Section 4.1 keeps the v0.3 rule and seed. Both
studies freeze the screened Stage 2 server before local selection.
The simulation runs all sites in one process and models the communication
protocol without a network.

[Stage 3 simulation results](studies/stage-3/) include the methods, paired
comparisons, sensitivity analysis and downloadable synthetic checkpoints.

## Run the studies

Use Python 3.10 or newer. Install a PyTorch build appropriate for your
hardware before installing the other requirements if you plan to use CUDA.
The reference environment used Python 3.12, NumPy 2.3.5 and PyTorch 2.9.1.
From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python scripts/run_ehr_simulation.py --seed 202701 --replications 100 --output runs/ehr_202701.json
python scripts/run_genomic_simulation.py --seed 202702 --replications 500 --output runs/genomic_202702.json
```

The EHR command reproduces 100 draws from v0.3. The genomic command uses 500
fresh paired draws to improve the precision of concordance comparisons.
The EHR runner uses CUDA if available. The small genomic study defaults to
CPU. Pass `--device cpu` or `--device cuda` to choose explicitly. For the small
CPU matrix products, the reference runs set `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 before starting Python.
Each notebook also contains a one-replication example. For a quick smoke test,

```sh
python scripts/run_ehr_simulation.py --patients 1000 --replications 1 --device cpu
python scripts/run_genomic_simulation.py --replications 1
```

A smaller EHR sample changes the design. Use the full commands for reporting.
A completed EHR checkpoint resumes immediately. Use a new file to repeat
the study and compare all fields except elapsed time with the old records.
Use `--cox-cutoff` to vary the genomic score threshold. The two descriptive
sensitivity settings are 1.25 and 1.96 on the same 500 draws. Keep the
primary threshold at 1.65 for the planned comparison. The `--error-budget`
option changes EHR selection or the **previous** genomic rule only.
Use separate output files for different settings. Genomic checkpoints use
`trans-vfl-3`. EHR checkpoints remain compatible with `trans-vfl-2`.

With `--output`, the runner saves an atomic JSON checkpoint after each replicate.
Rerun the same command to resume. The file records the environment,
requested run size, per-replicate seeds and metrics, selected counts,
penalties and line-search failure counts. A completed checkpoint is read
without recomputing the fits.
Different PyTorch versions, devices and math libraries can yield different fits.

## Study designs

| | Binary EHR | Genomic survival |
|---|---:|---:|
| Subjects | 100,000 | 200 |
| Fit / validation / test | 60,000 / 20,000 / 20,000 | 120 / 40 / 40 |
| Sites | 20 | 10 |
| Learned features per site | 50 | 25 |
| Active coordinates across sites | 400 of 1,000 | 25 of 250 |
| Stage 2 aligned rows | 6,000 | 120 |
| Stage 3 criterion | 0.05 relative error budget | 1.65 gradient score cutoff |
| Held-out metric | Accuracy at probability ≥ 0.5 | IPCW concordance through time 5 |

[Data generation and evaluation](trans_vfl/designs.py) implement the
heterogeneous Gaussian clinical blocks and randomly permuted support for EHR.
The survival design samples the 250 independent standard normal pathway scores
directly, as permitted by Section 4.2. Each represents a standardized sum over
20 disjoint genes. It generates proportional-hazards event times and independent
censoring. Known censoring survival enters only the concordance calculation.
A tied risk score earns half credit. The selection unit is a pathway.

Independent subjects are generated in aligned split order. Each site estimates
means and scales on fitting rows alone. The fitting functions receive neither
the coefficient vectors nor the true support. The test outcomes enter after
all fitting, screening and local tuning have finished.

## Estimator

1. [Collaborative training](trans_vfl/pretrain.py) trains site layers of widths
   32, 16 and 8 with two ReLUs and a scalar linear fusion server. Inputs are
   the frozen features. Site and server weights start as independent centered
   Gaussians with standard deviations 0.12 and 0.05, respectively. Biases
   start at zero. Adam uses 20 epochs at 0.001, with shuffled batches of 256
   for binary cross-entropy and full risk sets for the Cox partial likelihood.
   The Cox model has no fitted intercept. Tied event times use Breslow risk sets.
   Each site saves a local summary of Adam's final uncorrected second
   moments of the selection-layer gradients.
2. [Server screening](trans_vfl/screening.py) draws one common sample without
   replacement of size `min(N, max(120, ceil(0.1 N)))`. It holds the embeddings
   fixed and penalizes the norm of each component's input weights. The single
   linear score gives a one-coefficient group, so its group norm is the absolute
   coefficient and the proximal step is soft thresholding. The binary intercept
   is unpenalized. All penalties use the same three stratified folds within
   the sample. The server minimizes mean validation loss and refits on all
   sampled rows. It keeps absolute coefficients strictly above 1e-6 and zeros
   the others. The resulting weights, bias and coordinate mask are immutable.
3. [Local reconstruction](trans_vfl/pruning.py) varies only each site's selection
   matrix W. The selection bias and both head layers stay at their Stage 1 values.
   For all fitting subjects, Eq. (7) sums squared errors over screened coordinates
   and divides by twice the number of subjects. The group penalty sums row norms.
   The selection rules below share these fits. Stage 3 uses local features,
   supervised Stage 1 state and the screen. No outcomes or new gradients
   are sent to the sites for tuning.

Both proximal optimizers restart at the Stage 1 parameters for each penalty
in `[1e-5, 1e-4, 1e-3, 1e-2, 1e-1]`. Stage 2 breaks validation loss ties
in favor of the larger penalty. A fit uses up to 100 full-batch steps.
Each step starts at one and halves up to 30 times to obtain a nonincreasing
objective. The relative update tolerance is 1e-7. A failed line search is
counted and leaves the last accepted parameters in place.

### EHR selection and the previous genomic comparison

The Stage 1 local model is the teacher. A student is a fitted local model
with excluded rows of W zeroed. All comparisons use only the coordinates
retained by the fixed Stage 2 server.

1. **Rank the rows once per site.** For each row, zero it alone in the
   teacher and compute the root mean squared change in screened embeddings
   over the first `min(1024, N)` aligned fitting subjects. Multiply this
   change by the square root of the sum of Adam's final second moments
   across that row. Rank the products from highest to lowest, breaking ties
   by input order. The second moments reflect supervised Stage 1 training.
2. **Evaluate the same ordering for each of the five penalties.** For each
   prefix length from zero to the site's full feature count, keep the rows
   in that prefix whose fitted Euclidean norms exceed 1e-6. Zero all others.
   The number of nonzero rows can be smaller than the prefix length.
3. **Choose the smallest feasible support.** On local validation subjects,
   compute the sum of squared errors (SSE) between student and teacher. The
   cap is the site's error budget times the teacher's validation SSE around
   its **fitting-set** mean. For validation set $V$, teacher $e_i$, student
   $u_i$ and fitting-set teacher mean $\bar e_{\rm fit}$, require

   $$
   \sum_{i\in V}\|u_i-e_i\|_2^2
   \leq \delta\sum_{i\in V}\|e_i-\bar e_{\rm fit}\|_2^2.
   $$

   Among feasible candidates, minimize the actual number of nonzero rows,
   then validation SSE, then favor the larger penalty. If no feasible
   candidate uses fewer rows than the teacher, keep the teacher with zero
   reconstruction error. An empty screen returns no rows.

This remains the EHR rule with a budget of 0.05. The prior genomic
rule uses 0.30 and appears in the new simulations as `f3_previous`.

### Genomic selection

At each site, let $X_j$ denote the centered vector for pathway $j$ on the
$n$ fitting subjects. Let $G$ be the site's first full-risk-set gradient of
the Cox loss with respect to the embedding, centered by column. During the
existing first backward pass, [the site](trans_vfl/pretrain.py) computes

$$
A_j=\sqrt{n-1}\,\frac{\|X_j^\top G\|_2}{\|X_j\|_2\,\|G\|_F}.
$$

A zero denominator gives zero. With scalar linear fusion, each nonzero
site gradient is an outer product. The weight norm cancels, leaving the
absolute correlation with the derivative of the initial Cox loss with
respect to subject scores, scaled by $\sqrt{n-1}$. The site retains one
number per pathway. This summary is outcome-informed. It uses existing
training traffic and provides no additional privacy guarantee.

For each of the five fitted matrices, zero rows with $A_j < 1.65$ or fitted
norm at most 1e-6. On local validation subjects, choose the masked matrix
with the lowest SSE against the **original** teacher on screened components.
Break exact ties by fewer nonzero rows and then larger penalty. An empty
component screen returns zero rows. There is no dense fallback. The relative
reconstruction error is diagnostic and can exceed 0.30. The score cutoff is
a tuning parameter. It is neither a significance level nor a guarantee on FDR.

### Shared reference and development

The **additive comparison** (`f3_additive`) applies the same 1e-6 cutoff
to the five fitted matrices without the extra prefix masks. Each site
minimizes validation reconstruction loss plus the retained row fraction
times 1% of the loss from predicting zero on the screened outputs.

We developed the budget rule using seed 0. The genomic cutoff uses
development results from seeds 0 and 202701, including support recovery and
validation predictions. Its separate evaluation uses seed 202702. Each
individual fit excludes support truth and validation outcomes. See the
[evaluation plan](evaluation.md) for the fixed settings and loss margins.

Both local masks can remove rows above the norm cutoff, so the conclusions
of Theorems 1 and 2 require new justification for the final masked estimator.

### Prediction after pruning

The [fitted estimator](trans_vfl/core.py) exposes the three Section 3.5 scores.
The simulations reuse the following fits for paired comparisons.

| Score | Fusion server | Site parameters |
|---|---|---|
| f1 | Dense Stage 1 | Original |
| f2 | Screened Stage 2 | Original |
| f3 | Same fixed Stage 2 | EHR budget rule or genomic score filter |
| f3_previous (genomic only) | Same fixed Stage 2 | v0.3 budget rule |
| f3_additive (paired simulation) | Same fixed Stage 2 | Earlier additive rule |

```python
from trans_vfl import fit_trans_vfl

# x_fit, x_val and x_test are standardized float32 PyTorch tensors
# shaped (sites, subjects, features) on one device. Labels are NumPy vectors.
fit = fit_trans_vfl(x_fit, y_fit, x_val, stage1_seed=1, stage2_seed=2)
f1, f2, f3 = fit.predict_three(x_test)
final_scores = fit.predict(x_test)
```

For survival, pass the event indicator as `y_fit` and observed times as
`times=t_fit`. Outputs are logits or log-hazard scores. The final predictor
uses only selected coordinates, with excluded inputs represented by exact zero
server weights. The comparison f3 minus f2 isolates the local change, including
changes to weights of rows that survive. Accuracy and concordance are empirical
metrics. The fixed-server comparison remains the one in Theorem 3, whose
Lipschitz loss assumption requires its own check.

## Interpret the results

Use complete checkpoints from the planned runs. The comparison script
checks the study settings, ordered replicate indices and fit failure flags.

```sh
python scripts/compare_rules.py runs/ehr_202701.json runs/genomic_202702.json
```

For genomics the primary tests are a reduction in mean FDP relative to
v0.3 and a concordance loss of less than 0.01 relative to each of v0.3,
the unpruned screened model and the additive rule. The four one-sided bounds
are adjusted together. Positive `fdr_reduction` means a lower estimated
FDR. Positive `f3_minus_previous` means higher concordance. The per-draw
`fdp_minus_previous` has the opposite sign to the reported reduction.
The EHR prediction comparisons repeat the historical v0.3 analysis.
Check reproducibility on the original EHR seed separately from the new
genomic comparisons.

Assess feature recovery alongside prediction. Count retained rows and check
selection sensitivity (TPR), specificity (TNR) and false discovery rate
(FDR). The statistic `excess_tp` subtracts the expected true positives under
uniform random selection of the same number of rows at each site from the
observed true positives. The statistic `youden_j` equals TPR + TNR − 1.
The simulation uses the true support to evaluate these measures after fitting.
The `dense_fallback_rate` gives the fraction of sites that kept their original
teacher with a nonempty screen. It is zero by design under the Cox filter.
The genomic checkpoint records zero-based selected pathway indices within
each site for both rules. A positive error with zero teacher variation has
an infinite ratio, recorded as JSON null.

The [study runner](trans_vfl/simulations.py) reports unit-scale rates, sample
standard deviations and Monte Carlo standard errors. Differences are paired
within a replication. Undefined concordance is stored as JSON null and excluded
from the common evaluable replicates. The summary field `n` counts observations
of each statistic. Compute FDR as the mean of `fdp`. Counts are pooled across
sites before computing rates. Report `rows_per_site` for EHR and `selected` for
the total number of pathways. A dense result is possible. The procedure imposes
no fixed number of retained rows.

The reported seconds are cumulative fitting times including tuning, excluding
data generation and test evaluation. They can include first-run initialization.
`protocol_bytes` is a calculation for 32-bit embedding and gradient traffic,
one fresh screening upload and a packed eight-bit mask per site, with row
indices agreed in advance. It excludes transport overhead and test inference.
There is no additional training traffic for Stage 3.

To compare EHR budgets or genomic cutoffs on one validation split,
run the diagnostic separately. Add `--device cpu` or `--device cuda` to
choose hardware explicitly.

```sh
python scripts/check_pruning.py ehr --seed 202701 --index 0 --output runs/ehr_validation.json
python scripts/check_pruning.py genomic --seed 202702 --index 0 --output runs/genomic_validation.json
```

## Direct calls to Stage 3

Use `fit_trans_vfl` for automatic selection of the outcome-specific rule.
For direct calls to `prune_sites`, pass `row_activity=dense.row_activity`.
The default `rule="constrained"` uses a 0.05 budget. For the genomic study
also pass `rule="cox"`, `cox_activity=dense.cox_activity` and
`error_budget=0.30`. The result includes the previous budget comparison
in `.previous` for Cox and the shared additive comparison in `.additive`
for both studies. Use `rule="additive"` to fit only the original criterion.

## Migration from 0.1

The old standalone NumPy demonstration is available under
[`trans_vfl.legacy`](trans_vfl/legacy.py). Its marginal correlation screen is
separate from the revised estimator. The current `select_embedding_components`
is an alias of `screen_embeddings` and requires the Stage 1 server coefficients
and intercept. The old simulated row norms, known-coefficient prediction
and target-table constants have been removed from both runners. Use
`trans_vfl.simulations.run_study("ehr")` or `run_study("genomic")` in Python.
The runners compare the Trans-VFL variants above. External comparators,
image experiments and MIMIC-IV analyses are outside these two runners.
