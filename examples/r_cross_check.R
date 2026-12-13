#!/usr/bin/env Rscript
# Reproducible base-R cross-check for clinical-nonparam 1.0.0.
#
# Uses only base R (stats) plus jsonlite.  Every value written here is
# recomputed independently from the synthetic example CSVs and compared with
# the Python implementation in tests/test_r_crosscheck.py.
#
# Usage:
#   Rscript examples/r_cross_check.R [--emit tests/r_reference_nonparam.json]

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
emit <- "tests/r_reference_nonparam.json"
if (length(args) >= 2 && args[1] == "--emit") {
  emit <- args[2]
} else if (length(args) == 1 && args[1] != "--emit") {
  emit <- args[1]
}

script_path <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) == 1) {
    return(normalizePath(sub("^--file=", "", file_arg)))
  }
  normalizePath("examples/r_cross_check.R")
}
root <- dirname(dirname(script_path()))
ex <- function(name) file.path(root, "examples", name)

mw_df <- read.csv(ex("biomarker_two_group.csv"), stringsAsFactors = FALSE)
x <- mw_df$biomarker_ng_ml[mw_df$group == "control"]
y <- mw_df$biomarker_ng_ml[mw_df$group == "treatment"]

mw_exact <- wilcox.test(x, y, exact = TRUE, correct = FALSE, conf.int = TRUE)
mw_correct <- wilcox.test(x, y, exact = FALSE, correct = TRUE, conf.int = TRUE)
mw_plain <- wilcox.test(x, y, exact = FALSE, correct = FALSE)

pair_df <- read.csv(ex("paired_before_after.csv"), stringsAsFactors = FALSE)
d <- pair_df$before_bp - pair_df$after_bp
wx_exact <- wilcox.test(d, exact = TRUE, correct = FALSE, conf.int = TRUE)
wx_correct <- wilcox.test(d, exact = FALSE, correct = TRUE)

los_df <- read.csv(ex("los_three_group.csv"), stringsAsFactors = FALSE)
kt <- kruskal.test(los_df$los_days, factor(los_df$group))

fr_df <- read.csv(ex("friedman_long.csv"), stringsAsFactors = FALSE)
fr_mat <- xtabs(score ~ subject + condition, data = fr_df)
ft <- friedman.test(as.matrix(fr_mat))

cat_df <- read.csv(ex("contingency_2x2.csv"), stringsAsFactors = FALSE)
cat_tab <- table(factor(cat_df$arm), factor(cat_df$response))
fisher_fit <- fisher.test(cat_tab)

# Conditional MLE at high precision (R's default uniroot tolerance is ~1e-4).
fisher_mle_hp <- function(tb) {
  m <- sum(tb[, 1]); n <- sum(tb[, 2]); k <- sum(tb[1, ]); xv <- tb[1, 1]
  lo <- max(0, k - n); hi <- min(k, m); support <- lo:hi
  logdc <- dhyper(support, m, n, k, log = TRUE)
  dn <- function(ncp) {
    dd <- logdc + log(ncp) * support
    dd <- exp(dd - max(dd))
    dd / sum(dd)
  }
  mn <- function(ncp) {
    if (ncp == 0) return(lo)
    if (is.infinite(ncp)) return(hi)
    sum(support * dn(ncp))
  }
  if (xv == lo) return(0)
  if (xv == hi) return(Inf)
  mu <- mn(1)
  if (mu > xv) {
    uniroot(function(t) mn(t) - xv, c(1e-12, 1), tol = 1e-14)$root
  } else if (mu < xv) {
    1 / uniroot(function(t) mn(1 / t) - xv, c(.Machine$double.eps, 1), tol = 1e-14)$root
  } else {
    1
  }
}

dose_df <- read.csv(ex("dose_trend.csv"), stringsAsFactors = FALSE)
trend_fit <- prop.trend.test(dose_df$events, dose_df$totals,
                             score = seq_len(nrow(dose_df)))

cor_df <- read.csv(ex("correlation.csv"), stringsAsFactors = FALSE)
sp <- cor.test(cor_df$biomarker_ng_ml, cor_df$symptom_score, method = "spearman")
kd <- cor.test(cor_df$biomarker_ng_ml, cor_df$symptom_score, method = "kendall")

num <- function(v) unname(as.numeric(v))

out <- list(
  r_version = R.version.string,
  mann_whitney = list(
    exact = list(
      statistic = num(mw_exact$statistic),
      p_value = num(mw_exact$p.value),
      estimate = num(mw_exact$estimate),
      conf_int = num(mw_exact$conf.int)
    ),
    asym_correct = list(
      statistic = num(mw_correct$statistic),
      p_value = num(mw_correct$p.value),
      estimate = num(mw_correct$estimate),
      conf_int = num(mw_correct$conf.int)
    ),
    asym_nocorrect = list(
      statistic = num(mw_plain$statistic),
      p_value = num(mw_plain$p.value)
    )
  ),
  wilcoxon = list(
    exact = list(
      statistic = num(wx_exact$statistic),
      p_value = num(wx_exact$p.value),
      estimate = num(wx_exact$estimate),
      conf_int = num(wx_exact$conf.int)
    ),
    asym_correct = list(
      statistic = num(wx_correct$statistic),
      p_value = num(wx_correct$p.value)
    )
  ),
  kruskal = list(
    statistic = num(kt$statistic),
    df = num(kt$parameter),
    p_value = num(kt$p.value)
  ),
  friedman = list(
    statistic = num(ft$statistic),
    df = num(ft$parameter),
    p_value = num(ft$p.value)
  ),
  fisher = list(
    p_value = num(fisher_fit$p.value),
    odds_ratio = num(fisher_fit$estimate),
    conf_int = num(fisher_fit$conf.int),
    conditional_mle = num(fisher_fit$estimate),
    conditional_mle_hp = fisher_mle_hp(cat_tab),
    table = matrix(as.numeric(cat_tab), nrow = nrow(cat_tab), ncol = ncol(cat_tab))
  ),
  trend = list(
    statistic = num(trend_fit$statistic),
    p_value = num(trend_fit$p.value)
  ),
  spearman = list(
    rho = num(sp$estimate),
    S = num(sp$statistic),
    p_value = num(sp$p.value)
  ),
  kendall = list(
    tau = num(kd$estimate),
    T = num(kd$statistic),
    p_value = num(kd$p.value)
  ),
  inputs = list(
    mw_x = x,
    mw_y = y,
    paired_diff = d,
    kruskal_group = los_df$group,
    kruskal_value = los_df$los_days,
    friedman_subject = fr_df$subject,
    friedman_condition = fr_df$condition,
    friedman_score = fr_df$score,
    fisher_table = matrix(as.numeric(cat_tab), nrow = nrow(cat_tab), ncol = ncol(cat_tab)),
    trend_events = dose_df$events,
    trend_totals = dose_df$totals,
    cor_x = cor_df$biomarker_ng_ml,
    cor_y = cor_df$symptom_score
  )
)

dir.create(dirname(emit), recursive = TRUE, showWarnings = FALSE)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), emit)
cat("wrote", emit, "\n")
