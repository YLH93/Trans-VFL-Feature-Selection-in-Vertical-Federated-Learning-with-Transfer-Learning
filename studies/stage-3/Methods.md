# Proposed manuscript text for Stage 3

## Local selection and the final predictor

We used the same Stage 1 networks and Stage 2 group-lasso screen for all paired comparisons. The scalar linear server has one coefficient per input group. Consequently the group-lasso penalty reduces to the sum of absolute coefficients. We chose the penalty using three stratified folds, refitted the server on the screening sample, and set coefficients of absolute value at most $10^{-6}$ to zero. Let $K_m$ denote the retained components of site $m$. Write $\widehat W_m$ for its Stage 1 selection matrix and $u_{mi}(W)=[g_m(z_{mi};W)]_{K_m}$ for its screened output. Only $W$ varies during local reconstruction. We kept the selection bias, the subsequent layers and the screened server fixed. Thus the final score is

$$
f_3(z_i)=\widehat b_2+\sum_m \widehat a_{2,m,K_m}^{\top} u_{mi}(\widetilde W_m).
$$

The intermediate score $f_2$ uses the same server with $\widehat W_m$ in place of $\widetilde W_m$. We set the Cox intercept to zero. In both studies we fitted the local row-group-lasso reconstruction objective in Eq. (7) at $\lambda\in\{10^{-5},10^{-4},10^{-3},10^{-2},10^{-1}\}$. Let $\overline W_m(\lambda)$ denote a fitted matrix and let

$$
D_m(W)=\sum_{i\in V_m}\|u_{mi}(W)-u_{mi}(\widehat W_m)\|_2^2
$$

be its squared reconstruction error on local validation subjects. An empty $K_m$ implies $\widetilde W_m=0$.

### Right-censored genomic study

For this study we added a marginal filter to the selection of the local matrix. At the first full-risk-set backward pass in Stage 1, site $m$ computed a local association score. Let $x_{mj}$ be the centered fitting vector for pathway $j$ and $G_m$ the column-centered gradient of the Cox loss with respect to the site's embeddings, received in the same pass. For $n$ fitting subjects define

$$
A_{mj}=\sqrt{n-1}\;\frac{\|x_{mj}^{\top}G_m\|_2}{\|x_{mj}\|_2\|G_m\|_F},
$$

with $A_{mj}=0$ when the denominator vanishes. Under linear fusion, $G_m$ is the outer product of the centered score derivatives and the initial vector of server coefficients for site $m$. The coefficient norm cancels, so for nondegenerate columns the statistic is the absolute correlation with the initial score derivative times $\sqrt{n-1}$. Each site kept only the resulting pathway scores for this filter. The scores contain information from fitting outcomes through the ordinary training gradients. Local tuning required no additional communication, raw event indicators, survival times or validation outcomes.

For each candidate we set

$$
W^{\star}_{m,j\cdot}(\lambda)
=\overline W_{m,j\cdot}(\lambda)
\,\mathbf 1\{A_{mj}\ge 1.65\}
\,\mathbf 1\{\|\overline W_{m,j\cdot}(\lambda)\|_2>10^{-6}\}.
$$

We chose the matrix minimizing $D_m(W^{\star}_m(\lambda))$, breaking ties by fewer nonzero rows and then larger $\lambda$. The target remained the original screened embedding on all input pathways. We allowed a site to select no pathways. No fallback restored rows below the cutoff. We defined the final support by the nonzero rows of the chosen matrix. The cutoff was a simulation tuning choice with no nominal FDR interpretation.

### EHR study and the previous genomic comparison

The EHR criterion was unchanged. Each site ranked rows by the product of (i) the square root of the sum of Adam's final uncorrected second moments across the row and (ii) the root mean squared change in the screened embeddings from setting that row alone to zero. We computed the latter over the first $\min(1024,n)$ fitting subjects. Ties followed the input order. Each candidate kept a prefix of this ranking in a fitted matrix and zeroed all other rows and rows with norm at most $10^{-6}$. We searched every prefix length, including zero. Among candidates satisfying

$$
D_m(W)\leq\delta\sum_{i\in V_m}
\left\|u_{mi}(\widehat W_m)-n^{-1}\sum_{\ell\in\mathrm{fit}}u_{m\ell}(\widehat W_m)\right\|_2^2,
$$

we chose the fewest nonzero rows, breaking ties by lower validation error then larger penalty. We retained the teacher when no feasible candidate had fewer rows. We set $\delta=0.05$ for EHR and $\delta=0.30$ for the previous genomic comparison. The latter constraint applies only to the comparator.

## Development and evaluation

We used earlier simulated genomic draws with seeds 0 and 202701 for development, examining support recovery and validation predictions. We fixed the primary cutoff, comparisons and margin before generating 500 fresh draws with seed 202702. Each draw comprised 200 subjects split into 120 fitting, 40 validation and 40 test subjects. The 10 sites contributed 250 pathways in total, 25 of which were active. The evaluation used the same test subjects, fitted networks and screened server for each paired comparison. We also evaluated cutoffs of 1.25 and 1.96 descriptively. The EHR run repeated 100 draws of 100,000 subjects using the original seed 202701 to verify reproducibility.

We pooled pathway counts across sites within each draw, then estimated FDR as the mean of $\mathrm{FP}/\max(1,\mathrm{TP}+\mathrm{FP})$. We estimated the paired reduction in FDR relative to the previous criterion and the paired changes in inverse-probability-of-censoring weighted concordance through time 5 relative to the previous criterion, $f_2$, and the original additive criterion. We subtracted 2.2414 paired Monte Carlo standard errors from each mean contrast for approximate simultaneous one-sided 95% lower bounds (Bonferroni adjustment for four contrasts). We required a positive lower bound on FDR reduction and a lower bound above $-0.01$ on each change in concordance. This working margin has no clinical validation.

## Suggested results paragraph

Across 500 paired genomic replicates, the mean false discovery proportion decreased from 88.57% to 72.76% (reduction 15.81 percentage points, simultaneous lower bound 15.12 points). The mean number of selected pathways decreased from 177.45 to 30.68. On average, the revised criterion retained 8.32 of 25 active pathways and 22.36 of 225 inactive pathways, compared with 20.27 active and 157.18 inactive pathways under the previous rule. Sensitivity declined from 81.06% to 33.29%, whereas specificity increased from 30.14% to 90.06%. Test concordance was 0.5453 for the revised criterion and 0.5438 for the previous criterion (paired difference 0.00156, Monte Carlo SE 0.00373, simultaneous lower bound $-0.00681$). All three concordance contrasts met the prespecified 0.01 margin. The simulation shows a reduction in false discoveries at a substantial cost in sensitivity. Most selected pathways were still inactive.

## Implications for the proofs and discussion

- The final mask can delete rows with large fitted norms. Any bound on the change from the penalized matrix to the final matrix must account for all deleted rows. In particular, the squared Frobenius difference is the sum of squared norms of the deleted fitted rows.
- A support-recovery claim requires an additional argument that active pathways survive the gradient filter and the fitted norm threshold. A marginal association can be weak even for an active pathway. The score is no guarantee of false discovery control.
- The fixed-server comparison still uses the same fusion map for $f_2$ and $f_3$. The new genomic rule imposes no 0.30 cap on the resulting reconstruction error. Use the actual discrepancy when invoking a Lipschitz argument. The empirical concordance finding requires separate evidence.
- Describe the procedure as a proposed revision. The supplementary runs at 1.25 and 1.96 illustrate sensitivity to the cutoff. Choosing a different primary cutoff after reviewing those test results would require further independent evaluation.
