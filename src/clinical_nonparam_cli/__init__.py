"""clinical-nonparam: nonparametric and exact clinical biostatistics tests.

Pure Python (3.10+ standard library only).  The package exposes both a library
API and the ``clinical-nonparam`` console script.
"""

from .version import __version__

from .mannwhitney import mann_whitney
from .wilcoxon import wilcoxon_signed_rank, wilcoxon_paired_columns
from .kruskal import kruskal_wallis, dunn_test
from .friedman import friedman as friedman_test
from .friedman import conover_posthoc, nemenyi_posthoc
from .categorical import (
    fisher_2x2,
    fisher_freeman_halton,
    cochran_armitage,
    cochran_q,
    exact_binomial,
    spearman,
    kendall,
)
from .adjust import adjust as adjust_pvalues

__all__ = [
    "__version__",
    "mann_whitney",
    "wilcoxon_signed_rank",
    "wilcoxon_paired_columns",
    "kruskal_wallis",
    "dunn_test",
    "friedman_test",
    "conover_posthoc",
    "nemenyi_posthoc",
    "fisher_2x2",
    "fisher_freeman_halton",
    "cochran_armitage",
    "cochran_q",
    "exact_binomial",
    "spearman",
    "kendall",
    "adjust_pvalues",
]
