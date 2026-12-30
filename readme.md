# Trans-VFL

The default branch implements the Trans-VFL protocol specified in
Sections 2.4, 3.5 and 4 of `Project_3_Yilun.pdf` for the synthetic EHR
and genomic studies. Both use the additive Stage 3 validation criterion.
The screened Stage 2 server stays fixed for prediction after pruning.

This implementation describes how to run the protocol. The available
historical code does not establish which fits produced the earlier draft
tables. A run here is a separate calculation.

The [experiment branch](https://github.com/YLH93/Trans-VFL-Feature-Selection-in-Vertical-Federated-Learning-with-Transfer-Learning/tree/experiments/stage-3-tuning)
preserves both tuning variants, their tests and notebooks.
[Archived study files](studies/stage-3/) contain their existing results.
See [Separate tuning experiments](#separate-tuning-experiments) for details.

## Run the studies

Use the following commands for the manuscript protocol. To repeat the
archived tuning studies, use the commands on the experiment branch instead.
The simulation runs all sites in a single process.

Use Python 3.10 or newer. Install a PyTorch build appropriate for your
hardware before installing the other requirements if you plan to use CUDA.
The reference environment used Python 3.12, NumPy 2.3.5 and PyTorch 2.9.1.
From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python scripts/run_ehr_simulation.py --output runs/manuscript/ehr.json
python scripts/run_genomic_simulation.py --output runs/manuscript/genomic.json
```

Each study defaults to 100 independent replications. Seed 0 is a software
default for repeatability.
The EHR runner uses CUDA if available. The small genomic study defaults to
CPU. Pass `--device cpu` or `--device cuda` to choose explicitly. For the small
CPU matrix products, the reference runs set `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 before starting Python.
Each notebook also contains a one-replication example. For a quick smoke test,

```sh
python scripts/run_ehr_simulation.py --patients 1000 --replications 1 --device cpu
python scripts/run_genomic_simulation.py --replications 1
```

A smaller EHR sample changes the design. Use the full defaults for reporting.
With `--output`, the runner saves an atomic JSON checkpoint after each replicate.
Rerun the same command to resume. Choose a fresh output path to start over or
change settings. The file records the environment, requested run size,
per-replicate seeds and metrics, selected counts, penalties and line-search
failure counts. A completed checkpoint is read without recomputing the fits.
Manuscript checkpoints carry the identifier `trans-vfl-manuscript-1` and
record the rule, sparsity multiplier and row cutoff. The runner rejects
checkpoints from other protocols before saving. Different PyTorch versions,
devices and math libraries can yield different fits.

## Study designs

| | Binary EHR | Genomic survival |
|---|---:|---:|
| Subjects | 100,000 | 200 |
| Fit / validation / test | 60,000 / 20,000 / 20,000 | 120 / 40 / 40 |
| Sites | 20 | 10 |
| Learned features per site | 50 | 25 |
| Active coordinates across sites | 400 of 1,000 | 25 of 250 |
| Stage 2 aligned rows | 6,000 | 120 |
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
   Thresholding zeros rows of norm at most 1e-6. An empty screen yields an empty
   support. Each site chooses its penalty using the thresholded validation loss
   plus the retained fraction times 1% of the zero-output reference loss.
   This stage uses no outcomes and performs no server update.

Both proximal optimizers restart at the Stage 1 parameters for each penalty
in `[1e-5, 1e-4, 1e-3, 1e-2, 1e-1]`. Exact validation ties favor the larger
penalty. A fit uses up to 100 full-batch steps. Each step starts at one and
halves up to 30 times to obtain a nonincreasing objective. The relative update
tolerance is 1e-7. A failed line search is counted and leaves the last accepted
parameters in place.

### Local penalty selection

For each site and penalty, let $E$ contain the original screened Stage 1
outputs on the local validation rows $V$. Let $U_\lambda$ be the outputs of
the fitted candidate **after** thresholding. If $r_\lambda$ of $p$ input
rows survive, Section 4 selects the penalty minimizing

$$
\frac{\|U_\lambda-E\|_F^2}{2|V|}
+0.01\,\frac{\|E\|_F^2}{2|V|}\,\frac{r_\lambda}{p}.
$$

The second factor uses the uncentered loss from predicting zero. The input
features index rows of $W$, following Eq. (7), Algorithm 1 and the
simulation specification in Section 4. This fixes the orientation for the
sparsity fraction in Section 2.7. Every fitted row above the cutoff survives
in the selected matrix. There is no additional feature ranking or filter.

### Prediction after pruning

The [fitted estimator](trans_vfl/core.py) exposes the three Section 3.5 scores.

| Score | Fusion server | Site parameters |
|---|---|---|
| f1 | Dense Stage 1 | Original |
| f2 | Screened Stage 2 | Original |
| f3 | Same fixed Stage 2 | Locally fitted and thresholded |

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
metrics. The Lipschitz loss assumption of Theorem 3 requires its own check.

## Interpret the results

The [study runner](trans_vfl/simulations.py) reports unit-scale means, sample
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

To inspect why a local penalty won, replay one replicate on validation features.
These diagnostics also vary the sparsity multiplier and row cutoff separately,
without choosing settings on the test set.

```sh
python scripts/check_pruning.py ehr --index 0 --output runs/manuscript/ehr_validation.json
python scripts/check_pruning.py genomic --index 0 --output runs/manuscript/genomic_validation.json
```

## Separate tuning experiments

The [experiment branch](https://github.com/YLH93/Trans-VFL-Feature-Selection-in-Vertical-Federated-Learning-with-Transfer-Learning/tree/experiments/stage-3-tuning)
retains the EHR and earlier genomic reconstruction budgets, the later Cox
gradient filter, their command-line options, and their original checkpoints
in the [study archive](studies/stage-3/Stage-3-genomic.zip). The experimental
genomic comparison uses 500 draws. Its `f3_additive` is a paired reference
on those draws. Its `f3` uses the experimental filter.

To keep the two sets of code and outputs apart, create a separate checkout
from the repository root and follow its README.

```sh
git fetch origin experiments/stage-3-tuning
git worktree add --detach ../trans-vfl-stage3 origin/experiments/stage-3-tuning
```

The [archived evaluation plan](evaluation.md) and
[comparison script](scripts/compare_rules.py) apply only to those earlier
studies. You can still check the saved estimates directly from the
[archive instructions](studies/stage-3/) without training any models.

## Migration from 0.1

The old standalone NumPy demonstration is available under
[`trans_vfl.legacy`](trans_vfl/legacy.py). Its marginal correlation screen is
separate from the revised estimator. The current `select_embedding_components`
is an alias of `screen_embeddings` and requires the Stage 1 server coefficients
and intercept. The old simulated row norms, known-coefficient prediction
and target-table constants have been removed from both runners. Use
`trans_vfl.simulations.run_study("ehr")` or `run_study("genomic")` in Python.
This repository covers the three Trans-VFL predictors. External comparators,
image experiments and MIMIC-IV analyses are outside these two runners.
