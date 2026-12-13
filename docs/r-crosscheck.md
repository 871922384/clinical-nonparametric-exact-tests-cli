# R 4.6.1 numerical cross-check

Every statistic produced by `clinical-nonparam` is verified against **R 4.6.1**
(`stats`) using only base R plus `jsonlite`. The reference values are generated
from the same synthetic example CSVs that the Python test-suite reads, so there
is a single source of truth.

## Protocol

1. `examples/r_cross_check.R` reads the synthetic CSVs and recomputes each
   analysis with the R functions listed below.
2. It writes `tests/r_reference_nonparam.json` (full double precision,
   `jsonlite::toJSON(..., digits = NA)`).
3. `tests/test_r_crosscheck.py` replays the identical inputs through
   `clinical_nonparam_cli` and asserts agreement.

Run it yourself:

```bash
Rscript examples/r_cross_check.R --emit tests/r_reference_nonparam.json
python -m unittest tests.test_r_crosscheck -v
```

## R calls used

| Engine | R call |
| --- | --- |
| Mann-Whitney (exact) | `wilcox.test(x, y, exact = TRUE, correct = FALSE, conf.int = TRUE)` |
| Mann-Whitney (asymptotic) | `wilcox.test(x, y, exact = FALSE, correct = TRUE)` and `correct = FALSE` |
| Wilcoxon signed-rank (exact) | `wilcox.test(d, exact = TRUE, correct = FALSE, conf.int = TRUE)` |
| Kruskal-Wallis | `kruskal.test(value, factor(group))` |
| Friedman | `friedman.test(as.matrix(xtabs(score ~ subject + condition)))` |
| Fisher 2x2 | `fisher.test(table(factor(arm), factor(response)))` |
| Cochran-Armitage | `prop.trend.test(events, totals, score = 1:4)` |
| Spearman | `cor.test(x, y, method = "spearman")` |
| Kendall | `cor.test(x, y, method = "kendall")` |

The conditional MLE odds ratio is additionally recomputed in R at high
precision (`uniroot(..., tol = 1e-14)`) because `fisher.test()`'s default
`uniroot` tolerance is `~1.2e-4`.

## Observed agreement

On the bundled examples the maximum absolute differences are:

| Quantity | Max absolute delta |
| --- | --- |
| Mann-Whitney `U`, exact p, HL estimate, 95% CI | `< 5e-16` |
| Wilcoxon signed-rank `V`, exact p, pseudomedian, 95% CI | `0` |
| Kruskal-Wallis `H`, `df`, p | `< 2e-15` |
| Friedman `Q`, `df`, p | `< 3e-14` |
| Fisher 2x2 p, conditional MLE OR (high precision) | `< 3e-16` |
| Cochran-Armitage `chi2`, p | `< 2e-15` |
| Kendall tau-b, `T`, exact p | `< 4e-16` |
| Spearman rho, `S` | `< 6e-16` |

All of these are comfortably below the `1e-10` target.

## Known R approximations

Three R quantities are themselves approximate, so the cross-check uses the
appropriate reference or tolerance rather than pretending R is exact:

1. **Spearman exact p (`AS 89`)**. R's `cor.test(..., method = "spearman")`
   uses algorithm AS 89. At `n = 12`, `rho = 0.538` it reports
   `0.0749023`, whereas the exact permutation probability is `0.0749519`
   (difference `5e-5`). This package enumerates the exact distribution of
   `S = sum (rank_i - rank_j)^2` with an integer dynamic program; the
   implementation is validated against brute-force enumeration of all `9!`
   permutations in `tests/test_exactdist.py`. The cross-check therefore
   compares the Spearman p-value at `1e-4` while rho and `S` are compared at
   `1e-10`.
2. **`fisher.test()` conditional MLE and exact CI**. The default `uniroot`
   tolerance is `~1.2e-4`. This package solves the same monotone likelihood
   equation to `1e-15`, so the default R estimate differs by `~7e-4` while the
   high-precision R reference agrees to `1e-16`. The Cornfield CI is compared
   against R's default at 1% relative.
3. **Asymptotic Hodges-Lehmann CI**. R also builds this interval with
   `uniroot(tol = 1e-4)`, so exact-case CIs are compared at `1e-10` while the
   asymptotic CI is compared at `1e-3` absolute.

## `--r-code`

Every subcommand can print a self-contained base-R script that reproduces its
analysis:

```bash
clinical-nonparam mann-whitney --input examples/biomarker_two_group.csv \
  --group group --outcome biomarker_ng_ml --r-code | Rscript -
```

`tests/test_r_code_execution.py` executes these scripts with `Rscript` and
asserts a zero exit status whenever R is available.
