"""Unit tests for canonical GEC metrics (GLEU, Edit-F0.5, SARI, chrF++, bootstrap)."""

from __future__ import annotations

from eval.metrics import (
    compute_chrf_pp,
    compute_corpus_metrics,
    compute_edit_f05,
    compute_gleu,
    compute_sari,
    paired_bootstrap_test,
)


def test_canonical_metrics_rank_clean_correction_above_unedited_and_truncated() -> None:
    sources = [
        "He don't know why the kernel run slow on a apple device.",
        "There is many reasons why training need 8 chips.",
    ]
    refs = [
        ["He does not know why the kernel runs slowly on an Apple device."],
        ["There are many reasons why training needs 8 chips."],
    ]
    good = [
        "He does not know why the kernel runs slowly on an Apple device.",
        "There are many reasons why training needs 8 chips.",
    ]
    unedited = list(sources)
    truncated_hack = ["He knows.", "Training works."]

    assert compute_gleu(sources, good, refs) > compute_gleu(sources, unedited, refs) + 25.0
    assert compute_gleu(sources, good, refs) > compute_gleu(sources, truncated_hack, refs) + 40.0

    f05_good = compute_edit_f05(sources, good, refs)["f05"]
    f05_unedited = compute_edit_f05(sources, unedited, refs)["f05"]
    f05_hack = compute_edit_f05(sources, truncated_hack, refs)["f05"]
    assert f05_good == 100.0
    assert f05_unedited == 0.0
    assert f05_good > f05_hack + 80.0

    assert compute_sari(sources, good, refs) > compute_sari(sources, unedited, refs) + 20.0
    assert compute_chrf_pp(good, refs) > compute_chrf_pp(truncated_hack, refs) + 50.0

    summary = compute_corpus_metrics(sources, good, refs)
    assert summary.edit_f05 == 100.0
    assert summary.literal_retention_pct == 100.0
    assert summary.grammar_defects_per_100w == 0.0


def test_paired_bootstrap_significance() -> None:
    a = [50.0, 52.0, 48.0, 51.0, 49.0, 50.5, 49.5, 51.5]
    b = [62.0, 65.0, 61.0, 64.0, 63.0, 64.5, 62.5, 66.0]
    res = paired_bootstrap_test(a, b, n_resamples=500, seed=7)
    assert res["mean_diff"] > 10.0
    assert res["ci_95_low"] > 10.0
    assert res["p_value"] < 0.01
