"""Standard canonical GEC & writing alignment evaluation metrics.

Implements peer-reviewed evaluation metrics used in CoNLL-2014, BEA-2019, and JFLEG:
- **GLEU** (Napoles et al., ACL 2015): n-gram precision with penalized uncorrected source n-grams.
- **Edit-Span F0.5** (Dahlmeier & Ng, 2012 / Bryant et al., 2017): precision-weighted F0.5 over
  minimal token-level edits relative to source, selecting best-matching reference per sentence.
- **SARI** (Xu et al., TACL 2016): average of Add, Keep, and Delete n-gram F1/precision scores.
- **chrF++** (Popovic, 2017): character + word n-gram F-score via ``sacrebleu``.
- **Paired Bootstrap Significance Test**: 95% CI and p-value for paired system comparisons.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from rewards.writing_reward import (
    _INLINE_CODE_RE,
    _NUMBER_RE,
    _URL_RE,
    _detect_language,
    _score_fluency,
    _score_grammar,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9가-힣]+(?:['’-][A-Za-z]+)?|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").strip())


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


# ---------------------------------------------------------------------------
# 1. GLEU (Napoles et al., ACL 2015 — official JFLEG metric)
# ---------------------------------------------------------------------------


def compute_gleu_sentence(
    source: str,
    hypothesis: str,
    references: Sequence[str],
    max_n: int = 4,
    weight_penalty: float = 1.0,
) -> float:
    """Compute sentence-level GLEU-4 (in [0, 100]) against one or more references."""
    src_toks = [t.lower() for t in tokenize(source)]
    hyp_toks = [t.lower() for t in tokenize(hypothesis)]
    ref_tok_lists = [[t.lower() for t in tokenize(r)] for r in references if r.strip()]
    if not hyp_toks or not ref_tok_lists:
        return 0.0

    # Average over references (matching Napoles et al. multi-reference GLEU expectation)
    ref_scores: list[float] = []
    for ref_toks in ref_tok_lists:
        if not ref_toks:
            continue
        log_prec_sum = 0.0
        for n in range(1, max_n + 1):
            hyp_ng = _ngrams(hyp_toks, n)
            src_ng = _ngrams(src_toks, n)
            ref_ng = _ngrams(ref_toks, n)

            total_hyp = sum(hyp_ng.values())
            if total_hyp == 0:
                p_n = 1.0 / (len(hyp_toks) + 1)
            else:
                # Reward n-grams matching reference; penalize n-grams kept from source
                # that do not appear in the reference.
                match_ref = sum((hyp_ng & ref_ng).values())
                uncorrected = sum(((hyp_ng & src_ng) - ref_ng).values())
                numerator = max(0.0, match_ref - weight_penalty * uncorrected)
                # Smooth zero numerator to keep geometric mean well-defined
                p_n = (numerator + 1e-3) / (total_hyp + 1e-3)
            log_prec_sum += math.log(max(p_n, 1e-9))

        bp = 1.0 if len(hyp_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / len(hyp_toks))
        ref_scores.append(100.0 * bp * math.exp(log_prec_sum / max_n))

    return sum(ref_scores) / len(ref_scores) if ref_scores else 0.0


def compute_gleu(
    sources: Sequence[str],
    hypotheses: Sequence[str],
    references_list: Sequence[Sequence[str]],
) -> float:
    """Corpus-level GLEU-4 (Napoles et al., 2015) scaled to [0, 100]."""
    if not sources:
        return 0.0
    scores = [
        compute_gleu_sentence(s, h, refs)
        for s, h, refs in zip(sources, hypotheses, references_list)
    ]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# 2. Edit-Span F0.5 (CoNLL-2014 / BEA-2019 precision-weighted GEC metric)
# ---------------------------------------------------------------------------


def extract_edits(source_tokens: Sequence[str], target_tokens: Sequence[str]) -> set[tuple[int, int, tuple[str, ...]]]:
    """Extract minimal word-level edit spans ``(src_start, src_end, replacement_tokens)``."""
    sm = SequenceMatcher(None, source_tokens, target_tokens, autojunk=False)
    edits: set[tuple[int, int, tuple[str, ...]]] = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            edits.add((i1, i2, tuple(target_tokens[j1:j2])))
    return edits


def compute_edit_f05(
    sources: Sequence[str],
    hypotheses: Sequence[str],
    references_list: Sequence[Sequence[str]],
    beta: float = 0.5,
) -> dict[str, float]:
    """Compute corpus-level Edit-Span Precision, Recall, and F0.5 (in [0, 100]).

    Follows standard multi-reference GEC protocol: for each sentence, pick the
    reference maximizing sentence F0.5 (breaking ties by TP count) and accumulate
    corpus-level TP, FP, FN.
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0

    b2 = beta * beta
    for src, hyp, refs in zip(sources, hypotheses, references_list):
        src_toks = tokenize(src)
        hyp_toks = tokenize(hyp)
        hyp_edits = extract_edits(src_toks, hyp_toks)

        best_choice: tuple[float, int, int, int] | None = None
        for ref in refs:
            ref_edits = extract_edits(src_toks, tokenize(ref))
            tp = len(hyp_edits & ref_edits)
            fp = len(hyp_edits - ref_edits)
            fn = len(ref_edits - hyp_edits)
            denom = (1.0 + b2) * tp + b2 * fn + fp
            sent_f = ((1.0 + b2) * tp / denom) if denom > 0 else 1.0
            cand = (sent_f, tp, fp, fn)
            if best_choice is None or (cand[0], cand[1], -cand[2]) > (
                best_choice[0],
                best_choice[1],
                -best_choice[2],
            ):
                best_choice = cand

        if best_choice is not None:
            _, tp, fp, fn = best_choice
            total_tp += tp
            total_fp += fp
            total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f05 = (
        (1.0 + b2) * precision * recall / (b2 * precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": round(100.0 * precision, 2),
        "recall": round(100.0 * recall, 2),
        "f05": round(100.0 * f05, 2),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }


# ---------------------------------------------------------------------------
# 3. SARI (Xu et al., TACL 2016 — standard rewriting metric)
# ---------------------------------------------------------------------------


def _f1(prec: float, rec: float) -> float:
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_sari_sentence(
    source: str,
    hypothesis: str,
    references: Sequence[str],
    max_n: int = 4,
) -> float:
    """Compute sentence-level SARI (in [0, 100]) following Xu et al. (2016)."""
    src_toks = [t.lower() for t in tokenize(source)]
    hyp_toks = [t.lower() for t in tokenize(hypothesis)]
    ref_tok_lists = [[t.lower() for t in tokenize(r)] for r in references if r.strip()]
    if not ref_tok_lists:
        return 0.0

    num_refs = len(ref_tok_lists)
    add_scores: list[float] = []
    keep_scores: list[float] = []
    del_scores: list[float] = []

    for n in range(1, max_n + 1):
        src_ng = set(_ngrams(src_toks, n).keys())
        hyp_ng = set(_ngrams(hyp_toks, n).keys())
        ref_ng_counts: Counter[tuple[str, ...]] = Counter()
        for r_toks in ref_tok_lists:
            for g in set(_ngrams(r_toks, n).keys()):
                ref_ng_counts[g] += 1

        # ADD: n-grams in hyp not in src
        hyp_add = hyp_ng - src_ng
        ref_add = set(ref_ng_counts.keys()) - src_ng
        good_add = hyp_add & ref_add
        add_p = len(good_add) / len(hyp_add) if hyp_add else (1.0 if not ref_add else 0.0)
        add_r = len(good_add) / len(ref_add) if ref_add else (1.0 if not hyp_add else 0.0)
        add_scores.append(_f1(add_p, add_r))

        # KEEP: n-grams in both src and hyp, weighted by reference agreement
        hyp_keep = src_ng & hyp_ng
        ref_keep_weights = {g: ref_ng_counts[g] / num_refs for g in src_ng if ref_ng_counts[g] > 0}
        if hyp_keep or ref_keep_weights:
            keep_match = sum(ref_keep_weights.get(g, 0.0) for g in hyp_keep)
            keep_p = keep_match / len(hyp_keep) if hyp_keep else 0.0
            keep_r = keep_match / sum(ref_keep_weights.values()) if ref_keep_weights else 0.0
            keep_scores.append(_f1(keep_p, keep_r))
        else:
            keep_scores.append(1.0)

        # DELETE: n-grams in src removed in hyp (precision-based per Xu et al.)
        hyp_del = src_ng - hyp_ng
        ref_del_weights = {g: (num_refs - ref_ng_counts[g]) / num_refs for g in src_ng if ref_ng_counts[g] < num_refs}
        if hyp_del:
            del_p = sum(ref_del_weights.get(g, 0.0) for g in hyp_del) / len(hyp_del)
        else:
            del_p = 1.0 if not ref_del_weights else 0.0
        del_scores.append(del_p)

    return 100.0 * (sum(add_scores) / max_n + sum(keep_scores) / max_n + sum(del_scores) / max_n) / 3.0


def compute_sari(
    sources: Sequence[str],
    hypotheses: Sequence[str],
    references_list: Sequence[Sequence[str]],
) -> float:
    if not sources:
        return 0.0
    scores = [
        compute_sari_sentence(s, h, refs)
        for s, h, refs in zip(sources, hypotheses, references_list)
    ]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# 4. chrF++ (Popovic, 2017 via sacrebleu)
# ---------------------------------------------------------------------------


def compute_chrf_pp(
    hypotheses: Sequence[str],
    references_list: Sequence[Sequence[str]],
) -> float:
    """Compute corpus chrF++ (character + bigram word F-score) in [0, 100]."""
    if not hypotheses:
        return 0.0
    from sacrebleu.metrics import CHRF

    max_refs = max(len(r) for r in references_list)
    # Transpose into sacrebleu multi-reference layout: list[list[str]] of shape [num_refs, N]
    ref_streams: list[list[str]] = []
    for k in range(max_refs):
        ref_streams.append([refs[min(k, len(refs) - 1)] for refs in references_list])
    metric = CHRF(word_order=2)
    return float(metric.corpus_score(list(hypotheses), ref_streams).score)


# ---------------------------------------------------------------------------
# 5. Corpus summary + Paired Bootstrap Significance Test
# ---------------------------------------------------------------------------


@dataclass
class CorpusEvalSummary:
    n_samples: int
    gleu: float
    edit_f05: float
    edit_precision: float
    edit_recall: float
    sari: float
    chrf_pp: float
    grammar_defects_per_100w: float
    fluency_score: float
    literal_retention_pct: float
    length_ratio: float
    slop_rate_pct: float
    format_compliance_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_corpus_metrics(
    sources: Sequence[str],
    hypotheses: Sequence[str],
    references_list: Sequence[Sequence[str]],
    format_flags: Sequence[bool] | None = None,
) -> CorpusEvalSummary:
    """Compute all canonical and writing-quality metrics over a corpus."""
    n = len(sources)
    gleu = compute_gleu(sources, hypotheses, references_list)
    f05_dict = compute_edit_f05(sources, hypotheses, references_list)
    sari = compute_sari(sources, hypotheses, references_list)
    chrf = compute_chrf_pp(hypotheses, references_list)

    total_words = 0
    total_defects = 0
    fluency_vals: list[float] = []
    slop_hits = 0
    lit_total = 0
    lit_kept = 0
    len_ratios: list[float] = []

    for src, hyp, refs in zip(sources, hypotheses, references_list):
        lang = _detect_language(hyp or src)
        words = tokenize(hyp)
        total_words += max(len(words), 1)
        _, defects = _score_grammar(hyp, lang)
        total_defects += defects
        fl_score, style_pens = _score_fluency(hyp, lang)
        fluency_vals.append(fl_score)
        if style_pens > 0:
            slop_hits += 1

        literals = (
            set(_NUMBER_RE.findall(src))
            | set(_INLINE_CODE_RE.findall(src))
            | set(_URL_RE.findall(src))
        )
        for item in literals:
            lit_total += 1
            if item in hyp:
                lit_kept += 1

        ref_len = max(len(tokenize(refs[0])), 1) if refs else max(len(tokenize(src)), 1)
        len_ratios.append(len(words) / ref_len)

    fmt_pct = (
        100.0 * sum(1 for f in format_flags if f) / len(format_flags)
        if format_flags
        else 100.0
    )

    return CorpusEvalSummary(
        n_samples=n,
        gleu=round(gleu, 2),
        edit_f05=round(f05_dict["f05"], 2),
        edit_precision=round(f05_dict["precision"], 2),
        edit_recall=round(f05_dict["recall"], 2),
        sari=round(sari, 2),
        chrf_pp=round(chrf, 2),
        grammar_defects_per_100w=round(100.0 * total_defects / max(total_words, 1), 2),
        fluency_score=round(100.0 * (sum(fluency_vals) / max(len(fluency_vals), 1)), 2),
        literal_retention_pct=round(100.0 * lit_kept / lit_total, 2) if lit_total > 0 else 100.0,
        length_ratio=round(sum(len_ratios) / max(len(len_ratios), 1), 3),
        slop_rate_pct=round(100.0 * slop_hits / max(n, 1), 2),
        format_compliance_pct=round(fmt_pct, 2),
    )


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test of ``mean(scores_b - scores_a)``."""
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    rng = random.Random(seed)
    n = len(scores_a)
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    observed = sum(diffs) / n

    boot_means: list[float] = []
    non_positive = 0
    for _ in range(n_resamples):
        sample_mean = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot_means.append(sample_mean)
        if sample_mean <= 0.0:
            non_positive += 1

    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_resamples)]
    ci_high = boot_means[int(0.975 * n_resamples)]
    p_value = (non_positive + 1) / (n_resamples + 1)
    return {
        "mean_diff": round(observed, 3),
        "ci_95_low": round(ci_low, 3),
        "ci_95_high": round(ci_high, 3),
        "p_value": round(p_value, 4),
    }
