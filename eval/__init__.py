"""Canonical GEC & writing alignment evaluation metrics (GLEU, Edit-F0.5, SARI, chrF++)."""

from .metrics import (
    CorpusEvalSummary,
    compute_chrf_pp,
    compute_corpus_metrics,
    compute_edit_f05,
    compute_gleu,
    compute_sari,
    paired_bootstrap_test,
)

__all__ = [
    "CorpusEvalSummary",
    "compute_chrf_pp",
    "compute_corpus_metrics",
    "compute_edit_f05",
    "compute_gleu",
    "compute_sari",
    "paired_bootstrap_test",
]
