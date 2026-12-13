# clinical-nonparam

**Nonparametric and exact clinical biostatistics tests, rank-based effect sizes,
and Hodges-Lehmann confidence intervals — in a single zero-dependency Python CLI.**

`clinical-nonparam` is built for medical researchers working with skewed
biomarker or length-of-stay endpoints, and for AI coding agents that need a
deterministic, auditable statistical engine. It has **no third-party runtime
dependencies** (Python 3.10+ standard library only), produces
**byte-identical SVG** on macOS ARM64 and Linux x86_64, and every statistic is
**cross-verified against R 4.6.1** (`stats`) to better than `1e-10`.

- Project home and tools: <https://jikeyan.cn/en/tools/>
- MeSH-aligned research index: <https://global.jikeyan.cn/en/mesh/>
- Downloads: <https://jikeyan.cn/download/>
- Related repositories:
  [`jikeyan-research-mcp`](https://github.com/871922384/jikeyan-research-mcp) ·
  [`clinical-table1-baseline-cli`](https://github.com/871922384/clinical-table1-baseline-cli) ·
  [`clinical-multiple-testing-fdr-cli`](https://github.com/871922384/clinical-multiple-testing-fdr-cli)

> This is a pure biostatistics tool. It provides no clinical diagnosis,
> treatment, or prescribing advice, and all bundled example data are 100%
> synthetic (`SYN-` identifiers).

## Install

```bash
pip install .
clinical-nonparam --version        # 1.0.0
```

Or run straight from a checkout without installing:

```bash
PYTHONPATH=src python3 -m clinical_nonparam_cli --version
```

## Engines

| Command | What it computes |
| --- | --- |
| `mann-whitney` | Wilcoxon-Mann-Whitney `U`/`W`, tie-corrected `z`, exact or asymptotic two-sided p, Hodges-Lehmann median difference + 95% CI, Vargha-Delaney `A`, Cliff's delta, rank-biserial `r` |
| `wilcoxon-paired` | Signed-rank `V`, tie/zero-handled `z` and p, Walsh Hodges-Lehmann pseudomedian + 95% CI, matched-pairs rank-biserial `r` |
| `kruskal` | Tie-corrected Kruskal-Wallis `H`, `df`, p, `epsilon^2`, `eta_H^2`, all-pairwise Dunn `z` with `holm`/`bonferroni`/`bh` |
| `friedman` | Tie-corrected Friedman `Q`, `df`, p, Kendall's `W`, Conover or Nemenyi post-hoc with multiplicity adjustment |
| `exact-categorical` | 2x2 Fisher (two-sided/left/right, mid-p, exact conditional OR and Cornfield CI), R x C Fisher-Freeman-Halton (exact or seeded Monte Carlo), Cochran-Armitage trend, Cochran's Q, exact binomial + Clopper-Pearson, Spearman rho and Kendall tau-b with Fisher-z confidence intervals |
| `plot-comparison` | Publication-ready SVG box plot with deterministic jitter and a test-summary panel |
| `plot-hl-ci` | SVG forest plot of Hodges-Lehmann shifts and 95% CIs with a zero reference line |
| `engines` | Machine-readable engine catalogue |

## Quick start

```bash
# Two-sample rank-sum with exact p and Hodges-Lehmann CI
clinical-nonparam mann-whitney \
  --input examples/biomarker_two_group.csv \
  --group group --outcome biomarker_ng_ml --exact

# Same analysis as JSON
clinical-nonparam mann-whitney \
  --input examples/biomarker_two_group.csv \
  --group group --outcome biomarker_ng_ml --json

# Print the equivalent base-R script
clinical-nonparam mann-whitney \
  --input examples/biomarker_two_group.csv \
  --group group --outcome biomarker_ng_ml --r-code

# Paired analysis
clinical-nonparam wilcoxon-paired \
  --input examples/paired_before_after.csv \
  --before before_bp --after after_bp

# Three-group Kruskal-Wallis with Dunn post-hoc
clinical-nonparam kruskal \
  --input examples/los_three_group.csv \
  --group group --outcome los_days --posthoc holm

# Friedman test from long format
clinical-nonparam friedman \
  --input examples/friedman_long.csv \
  --subject subject --condition condition --outcome score

# 2x2 Fisher exact test
clinical-nonparam exact-categorical --test fisher --table "8,2;3,9"

# Cochran-Armitage trend
clinical-nonparam exact-categorical --test trend \
  --input examples/dose_trend.csv --group dose_group \
  --events events --totals totals

# Deterministic SVG gallery
bash scripts/build_gallery.sh
```

## Library use

```python
from clinical_nonparam_cli import mann_whitney, kruskal_wallis, fisher_2x2

res = mann_whitney([1.2, 2.4, 2.9, 3.5], [2.0, 3.1, 3.9, 5.2], exact=True)
print(res["p_value"], res["estimate"], res["conf_int"])
print(res["effect_sizes"]["cliffs_delta"])
```

All engines return plain dictionaries with stable keys, which makes them easy
to serialise, snapshot, or feed to an LLM agent. `--json` output is strict:
non-finite floats become the strings `"Inf"` / `"-Inf"` and undefined values
become `null`.

## Statistical conventions

- **Exact p-values** use integer dynamic programming (`rank_sum_counts`,
  `signed_rank_counts`) and reproduce R's `pwilcox` / `psignrank` exactly,
  including the two-sided convention
  `min(2 * P(U <= u), 2 * P(U >= u), 1)`.
- **Hodges-Lehmann estimate** is always the median of all `n1 * n2` pairwise
  differences (two-sample) or the median of the Walsh averages
  `(d_i + d_j) / 2` (paired). Confidence intervals use the Moses/Bauer
  order-statistic algorithm in the exact case and R's `W(d)` root-finding
  algorithm in the asymptotic case.
- **Ties** use average ranks and the standard `sum(t^3 - t)` variance
  correction; exact p-values fall back to the normal approximation with a
  note, exactly as `stats::wilcox.test` does.
- **Effect sizes**: Vargha-Delaney `A = U / (n1 n2)`, Cliff's delta `= 2A - 1`,
  rank-biserial `r = 2A - 1` for the two-sample case, and
  `r = (V+ - V-) / (V+ + V-)` for matched pairs.
- **Post-hoc**: Dunn (1964) `z` for Kruskal-Wallis; Conover-Iman `t` or
  Nemenyi studentized-range `q` for Friedman, each with `holm`, `bonferroni`,
  or Benjamini-Hochberg adjustment.

## Reproducibility

- `examples/r_cross_check.R` recomputes every statistic with base R `stats`
  and `jsonlite` and writes `tests/r_reference_nonparam.json`.
- `tests/test_r_crosscheck.py` replays the same synthetic examples through
  this package and asserts agreement to `< 1e-10` on statistics, p-values,
  and Hodges-Lehmann estimates.
- See [`docs/r-crosscheck.md`](docs/r-crosscheck.md) for the full protocol and
  the exact R calls used.
- SVG coordinates are snapped to six decimals and formatted to two decimals,
  so `bash scripts/build_gallery.sh && git diff --exit-code -- gallery` is a
  hard determinism gate in CI.

## Compliance

- 100% synthetic data (`SYN-` identifiers); no real patient PHI and no real
  hospital names.
- Pure biostatistics and nonparametric hypothesis testing; no diagnosis,
  treatment, or prescribing advice.
- No Clarivate JCR / Impact Factor / CAS quartile claims, no paywall bypass,
  and no mainland-unfiled LLM brand mentions.

## License

MIT. See [LICENSE](LICENSE).
