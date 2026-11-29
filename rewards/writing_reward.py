"""Multi-objective syntactic, grammatical & verifiable-edit reward for VeRL GRPO on TorchTPU.

Designed for VeRL's ``reward.custom_reward_function.path`` hook:
    reward.custom_reward_function.path=/path/to/rewards/writing_reward.py
    reward.custom_reward_function.name=compute_score

Supports three controlled reward modes via ``VERL_REWARD_MODE``:
- ``verifiable_gated`` (default, Ours):
    Combines verifiable token-level Edit-Span F0.5 + GLEU-4 + syntactic lint (0.45),
    factual & literal preservation with hard safety gate (0.25), stylistic fluency &
    anti-slop penalties (0.20), and strict ``<revised>...</revised>`` format (0.10).
    Eliminates both Base over-paraphrasing AND heuristic near-copy under-correction bias.
- ``heuristic_gated`` / ``multi_objective`` (Ablation A):
    Regex grammar + fluency + token-overlap preservation without Edit-Span F0.5/GLEU.
    Exposes conservative under-correction (near-copy) bias when syntax errors fall outside
    fixed regex rules.
- ``grammar_only`` (Ablation B):
    Single-objective regex grammar (0.90) + format (0.10) without preservation gate or
    anti-slop penalties. Exposes single-objective reward hacking (truncation/meaning drift).

NOTE: Intentionally avoids ``from __future__ import annotations`` so VeRL's dynamic
``importlib.util.spec_from_file_location`` loader (which does not register the module
in ``sys.modules``) can construct dataclasses cleanly across Ray workers.
"""

import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

# ---------------------------------------------------------------------------
# Compiled patterns (zero-dependency, deterministic, safe across Ray workers)
# ---------------------------------------------------------------------------

_REVISED_TAG = re.compile(r"<revised>\s*(.*?)\s*</revised>", re.DOTALL | re.IGNORECASE)
_THINK_TAG = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_STRAY_TAG = re.compile(r"</?(?:revised|think)>", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z0-9가-힣]+(?:['’-][A-Za-z]+)?")
_EVAL_TOKEN_RE = re.compile(r"[A-Za-z0-9가-힣]+(?:['’-][A-Za-z]+)?|[^\w\s]")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*%?\b")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

# Grammatical / mechanical defect detectors (English + Korean)
_DOUBLED_WORD = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
_INDEFINITE_A_VOWEL = re.compile(
    r"\b(?:a)\s+(?!(?:uni|use|user|euro|one|once|u\.s\.|uk)\b)[aeiou][a-z]+\b",
    re.IGNORECASE,
)
_INDEFINITE_AN_CONSONANT = re.compile(
    r"\b(?:an)\s+(?!(?:hour|honest|honor|honour|heir|mba|ml|nlp|llm|api|sql|ssh|http|html|xla|f|h|l|m|n|r|s|x)\b)[bcdfghjklmnpqrstvwxyz][a-z]+\b",
    re.IGNORECASE,
)
_COMMON_SVA_ERRORS = re.compile(
    r"\b(?:he|she|it)\s+(?:are|were|have|do|don't|go|make|need|want)\b|"
    r"\b(?:they|we|you)\s+(?:is|was|has|does|doesn't)\b|"
    r"\bthere\s+is\s+(?:many|several|multiple|numerous|two|three|four|five)\b|"
    r"\b(?:does|did)\s+(?:not\s+)?[a-z]+(?:ed|ing)\b|"
    r"\b(?:can|could|should|would|will|must)\s+(?:to\s+)[a-z]+\b",
    re.IGNORECASE,
)
_COMMON_TYPOS = re.compile(
    r"\b(?:teh|recieve|seperate|occured|untill|wich|becuase|definately|accomodate|"
    r"grammer|enviroment|managment|performace|wierd|thier)\b",
    re.IGNORECASE,
)
_BAD_SPACING = re.compile(r"\s+[,.;:!?]|[,.;:!?][A-Za-z가-힣]|  +")
_LOWERCASE_SENTENCE_START = re.compile(r"(?:^|[.!?]\s+)[a-z][a-z']*\b")
_KO_BAD_SPACING = re.compile(r"[가-힣][.!?][가-힣]|  +")

# Stylistic / anti-slop detectors (EN + KR)
_BOILERPLATE = re.compile(
    r"^(?:certainly|absolutely|of course|sure|here is|here's)[!,.:\s]|"
    r"\b(?:i hope this helps|feel free to ask|let me know if you need)\b|"
    r"^(?:물론입니다|네[,! ]|좋습니다[.! ]|수정된 문장은 다음과 같습니다)|"
    r"(?:도움이 되었기를 바랍니다|추가 질문이 있으시면)",
    re.IGNORECASE,
)
_SYCOPHANCY = re.compile(
    r"^(?:great|excellent|fantastic|insightful)\s+(?:question|point|draft)|"
    r"^(?:정말\s+|아주\s+)?(?:좋은|훌륭한|날카로운)\s+(?:질문|지적|초안)",
    re.IGNORECASE,
)
_CONTRAST_CLICHE = re.compile(
    r"\bnot\s+(?:just|only|merely)\b.{0,80}\bbut\s+(?:also\s+)?\b|"
    r"(?:단순히|단지|그저).{0,40}(?:아니라|넘어)",
    re.IGNORECASE,
)
_AI_BUZZWORDS = re.compile(
    r"\b(?:delve|tapestry|testament|paramount|pivotal|realm|foster|embark|"
    r"underscore|ever-evolving|game-changer|unlock the power)\b",
    re.IGNORECASE,
)
_EM_DASH_SPAM = re.compile(r"—|--")
_KO_TRANSLATIONESE = re.compile(
    r"(?:할 수 있습니다|것입니다|통해|제공합니다|기여합니다|보장합니다|있어서)"
)

_LT_TOOL: Any = None
_LT_INIT_ATTEMPTED = False


def _get_language_tool() -> Any:
    global _LT_TOOL, _LT_INIT_ATTEMPTED
    if _LT_INIT_ATTEMPTED:
        return _LT_TOOL
    _LT_INIT_ATTEMPTED = True
    if os.environ.get("VERL_WRITING_USE_LANGUAGETOOL", "0") != "1":
        return None
    try:
        import language_tool_python  # type: ignore[import-not-found]

        _LT_TOOL = language_tool_python.LanguageTool("en-US")
    except Exception:
        _LT_TOOL = None
    return _LT_TOOL


@dataclass(frozen=True)
class RewardWeights:
    """Convex weights for the multi-objective writing alignment reward."""

    grammar: float = 0.35
    fluency: float = 0.25
    preservation: float = 0.30
    format: float = 0.10


@dataclass(frozen=True)
class VerifiableRewardWeights:
    """Convex weights for the Verifiable Edit + Preservation Gated GRPO reward."""

    edit_quality: float = 0.45
    preservation: float = 0.25
    fluency: float = 0.20
    format: float = 0.10


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed per-axis scores for logging, ablations, and reward debugging."""

    total: float
    grammar: float
    fluency: float
    preservation: float
    format: float
    extracted_text: str
    grammar_defects: int
    style_penalties: int
    language: str
    edit_f05: float = 0.0
    gleu: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_language(text: str) -> str:
    hangul_count = sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")
    latin_count = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    if hangul_count > latin_count:
        return "ko"
    return "en"


def _extract_revised(solution_str: str) -> tuple[str, float]:
    """Extract revised text and compute format adherence score in [0, 1]."""
    raw = (solution_str or "").strip()
    if not raw:
        return "", 0.0

    revised_match = _REVISED_TAG.search(raw)
    has_think = bool(_THINK_TAG.search(raw))

    if revised_match:
        extracted = revised_match.group(1).strip()
        if not extracted:
            return "", 0.1
        # Penalize stray unclosed tags leaking into extracted text or trailing after </revised>
        remainder = _THINK_TAG.sub("", _REVISED_TAG.sub("", raw, count=1)).strip()
        has_stray = bool(_STRAY_TAG.search(extracted)) or bool(_STRAY_TAG.search(remainder))
        if has_stray:
            extracted = _STRAY_TAG.sub("", extracted).strip()
            return extracted, 0.55
        if len(remainder) > 24:
            # Penalize chatty text emitted outside <think> and <revised>
            return extracted, 0.70
        score = 1.0 if has_think else 0.92
        return extracted, score

    # Fallback: strip <think> block and any unclosed tags, penalize missing <revised>...</revised>
    cleaned = _THINK_TAG.sub("", raw)
    cleaned = _STRAY_TAG.sub("", cleaned).strip()
    if not cleaned:
        return "", 0.0
    return cleaned, 0.25


def _has_balanced_delimiters(text: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return False
    if stack:
        return False
    unescaped_quotes = len(re.findall(r'(?<!\\)"', text))
    return unescaped_quotes % 2 == 0


def _score_grammar(text: str, lang: str) -> tuple[float, int]:
    """Compute deterministic syntactic & mechanical accuracy score in [0, 1]."""
    words = _WORD_RE.findall(text)
    if not words:
        return 0.0, 1

    defects = 0
    if lang == "en":
        defects += len(_DOUBLED_WORD.findall(text))
        defects += len(_INDEFINITE_A_VOWEL.findall(text))
        defects += len(_INDEFINITE_AN_CONSONANT.findall(text))
        defects += len(_COMMON_SVA_ERRORS.findall(text))
        defects += len(_COMMON_TYPOS.findall(text))
        defects += len(_BAD_SPACING.findall(text))
        defects += len(_LOWERCASE_SENTENCE_START.findall(text))
    else:
        defects += len(_KO_BAD_SPACING.findall(text))
        defects += len(_BAD_SPACING.findall(text))

    if len(words) >= 4 and text[-1] not in ".!?。！？\"'”’)]":
        defects += 1

    if not _has_balanced_delimiters(text):
        defects += 1

    lt = _get_language_tool() if lang == "en" else None
    if lt is not None:
        try:
            matches = lt.check(text)
            defects += len(matches)
        except Exception:
            pass

    error_rate = defects / max(len(words) / 10.0, 1.0)
    score = math.exp(-0.85 * error_rate)
    return max(0.0, min(1.0, score)), defects


def _score_fluency(text: str, lang: str) -> tuple[float, int]:
    """Compute stylistic fluency & anti-slop score in [0, 1]."""
    words = [w.casefold() for w in _WORD_RE.findall(text)]
    if len(words) < 2:
        return 0.2, 1

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    penalty_events = 0
    score = 1.0

    if _BOILERPLATE.search(text):
        score -= 0.35
        penalty_events += 1
    if _SYCOPHANCY.search(text):
        score -= 0.20
        penalty_events += 1

    cliche_hits = len(_CONTRAST_CLICHE.findall(text))
    if cliche_hits:
        score -= min(0.25, 0.12 * cliche_hits)
        penalty_events += cliche_hits

    if lang == "en":
        buzz_hits = len(_AI_BUZZWORDS.findall(text))
        if buzz_hits:
            score -= min(0.25, 0.10 * buzz_hits)
            penalty_events += buzz_hits
        em_dashes = len(_EM_DASH_SPAM.findall(text))
        if em_dashes >= 2:
            score -= min(0.15, 0.06 * (em_dashes - 1))
            penalty_events += em_dashes - 1
    else:
        trans_hits = len(_KO_TRANSLATIONESE.findall(text))
        if trans_hits >= 2:
            score -= min(0.25, 0.08 * (trans_hits - 1))
            penalty_events += trans_hits - 1

    ttr = len(set(words)) / len(words)
    if len(words) >= 12 and ttr < 0.45:
        score -= 0.20
        penalty_events += 1

    # Penalize verbatim duplicated sentences (observed glitch under sparse edit rewards)
    if len(sentences) >= 2:
        norm_sents = [re.sub(r"\s+", " ", s.casefold()).strip() for s in sentences if len(_WORD_RE.findall(s)) >= 3]
        dup_count = len(norm_sents) - len(set(norm_sents))
        if dup_count > 0:
            score -= min(0.40, 0.25 * dup_count)
            penalty_events += dup_count

    if len(sentences) >= 3:
        openings = []
        for s in sentences:
            s_words = _WORD_RE.findall(s.lower())
            if s_words:
                openings.append(s_words[0])
        if openings:
            most_common_count = Counter(openings).most_common(1)[0][1]
            if most_common_count / len(openings) >= 0.5 and most_common_count >= 2:
                score -= 0.15
                penalty_events += 1

        lengths = [len(_WORD_RE.findall(s)) for s in sentences]
        mean_len = sum(lengths) / len(lengths)
        variance = sum((length - mean_len) ** 2 for length in lengths) / len(lengths)
        std_len = math.sqrt(variance)
        if mean_len >= 8 and std_len < 1.0:
            score -= 0.08
            penalty_events += 1

    return max(0.0, min(1.0, score)), penalty_events


def _token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Fast self-contained verifiable GEC metrics (Edit-Span F0.5 + GLEU-4)
# ---------------------------------------------------------------------------


def _eval_tokens(text: str) -> list[str]:
    return [t.lower() for t in _EVAL_TOKEN_RE.findall((text or "").strip())]


def _extract_edit_spans(src_toks: Sequence[str], tgt_toks: Sequence[str]) -> Counter:
    matcher = SequenceMatcher(None, src_toks, tgt_toks, autojunk=False)
    edits: Counter = Counter()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits[(i1, i2, tuple(tgt_toks[j1:j2]))] += 1
    return edits


def _compute_edit_f05_unit(source: str, hypothesis: str, reference: str) -> float:
    """Sentence-level Edit-Span F0.5 in [0, 1] (cannot be gamed by near-copying)."""
    src_toks = _eval_tokens(source)
    hyp_toks = _eval_tokens(hypothesis)
    ref_toks = _eval_tokens(reference)
    if not hyp_toks:
        return 0.0

    hyp_edits = _extract_edit_spans(src_toks, hyp_toks)
    ref_edits = _extract_edit_spans(src_toks, ref_toks)

    if not ref_edits:
        # Source is already grammatically clean: reward keeping it clean, penalize churn.
        return 1.0 if not hyp_edits else max(0.0, 1.0 - 0.35 * len(hyp_edits))
    if not hyp_edits:
        # Source had errors but model copied verbatim -> strictly 0.0!
        return 0.0

    tp = sum((hyp_edits & ref_edits).values())
    if tp == 0:
        # Partial credit only for token-level edit-operation proximity (still capped low)
        return 0.0
    pred_n = sum(hyp_edits.values())
    gold_n = sum(ref_edits.values())
    precision = tp / pred_n
    recall = tp / gold_n
    beta2 = 0.25
    return (1.0 + beta2) * precision * recall / (beta2 * precision + recall)


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _compute_gleu_unit(source: str, hypothesis: str, reference: str, max_n: int = 4) -> float:
    """Sentence-level GLEU-4 in [0, 1] (Napoles et al., ACL 2015)."""
    src_toks = _eval_tokens(source)
    hyp_toks = _eval_tokens(hypothesis)
    ref_toks = _eval_tokens(reference)
    if not hyp_toks or not ref_toks:
        return 0.0

    log_prec_sum = 0.0
    for n in range(1, max_n + 1):
        hyp_ng = _ngrams(hyp_toks, n)
        src_ng = _ngrams(src_toks, n)
        ref_ng = _ngrams(ref_toks, n)
        total_hyp = sum(hyp_ng.values())
        if total_hyp == 0:
            p_n = 1.0 / (len(hyp_toks) + 1)
        else:
            match_ref = sum((hyp_ng & ref_ng).values())
            uncorrected_src = sum(((hyp_ng & src_ng) - ref_ng).values())
            numerator = max(0.0, float(match_ref - uncorrected_src))
            p_n = (numerator + 0.5) / (total_hyp + 0.5)
        log_prec_sum += math.log(max(p_n, 1e-9))

    bp = 1.0 if len(hyp_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / max(len(hyp_toks), 1))
    return max(0.0, min(1.0, bp * math.exp(log_prec_sum / max_n)))


def _score_preservation(
    revised: str,
    ground_truth: str | None,
    source_text: str | None,
) -> float:
    """Guard against reward hacking via semantic, numeric, and reference preservation."""
    revised_words = [w.casefold() for w in _WORD_RE.findall(revised)]
    if not revised_words:
        return 0.0

    scores: list[float] = []

    # 1. Exact retention of critical literals (numbers, inline code, URLs) from source
    anchor_text = source_text or ground_truth or ""
    if anchor_text:
        anchor_literals = (
            set(_NUMBER_RE.findall(anchor_text))
            | set(_INLINE_CODE_RE.findall(anchor_text))
            | set(_URL_RE.findall(anchor_text))
        )
        if anchor_literals:
            kept = sum(1 for item in anchor_literals if item in revised)
            scores.append(kept / len(anchor_literals))

    # 2. Length ratio guard relative to source/reference (prevents truncation or bloat)
    ref_for_len = ground_truth or source_text or ""
    if ref_for_len:
        ref_words = [w.casefold() for w in _WORD_RE.findall(ref_for_len)]
        if ref_words:
            ratio = len(revised_words) / len(ref_words)
            if 0.68 <= ratio <= 1.38:
                length_score = 1.0
            else:
                distance = min(abs(ratio - 0.68), abs(ratio - 1.38))
                length_score = math.exp(-2.2 * distance)
            scores.append(length_score)

    # 3. Reference alignment when ground_truth is supplied
    if ground_truth and ground_truth.strip():
        gt_words = [w.casefold() for w in _WORD_RE.findall(ground_truth)]
        tok_f1 = _token_f1(revised_words, gt_words)
        seq_sim = SequenceMatcher(None, revised.strip().lower(), ground_truth.strip().lower()).ratio()
        ref_alignment = 0.55 * tok_f1 + 0.45 * seq_sim
        scores.append(ref_alignment)

    if not scores:
        base_score = 0.5
    else:
        base_score = sum(scores) / len(scores)

    # 4. Anti-copy guard when source_text has known defects and differs from ground_truth
    if source_text and ground_truth and source_text.strip() != ground_truth.strip():
        if revised.strip() == source_text.strip():
            base_score *= 0.35

    return max(0.0, min(1.0, base_score))


def evaluate_writing_reward(
    solution_str: str,
    ground_truth: str | None = None,
    extra_info: dict[str, Any] | None = None,
    weights: RewardWeights | None = None,
    mode: str = "heuristic_gated",
) -> RewardBreakdown:
    """Evaluate all sub-objectives and return a structured ``RewardBreakdown``."""
    extra = extra_info or {}
    source_text = extra.get("source_text") or extra.get("original_text")

    extracted, format_score = _extract_revised(solution_str)
    if not extracted:
        return RewardBreakdown(
            total=0.0,
            grammar=0.0,
            fluency=0.0,
            preservation=0.0,
            format=format_score,
            extracted_text="",
            grammar_defects=1,
            style_penalties=1,
            language="en",
            edit_f05=0.0,
            gleu=0.0,
        )

    lang = extra.get("language") or _detect_language(extracted)
    grammar_score, grammar_defects = _score_grammar(extracted, lang)
    fluency_score, style_penalties = _score_fluency(extracted, lang)
    preservation_score = _score_preservation(extracted, ground_truth, source_text)

    edit_f05 = 0.0
    gleu = 0.0
    if source_text and ground_truth and ground_truth.strip():
        edit_f05 = _compute_edit_f05_unit(source_text, extracted, ground_truth)
        gleu = _compute_gleu_unit(source_text, extracted, ground_truth)

    if mode == "verifiable_gated" and source_text and ground_truth and ground_truth.strip():
        vw = VerifiableRewardWeights()
        # Combine verifiable edit precision/recall (Edit-F0.5 + GLEU) with syntactic lint.
        # Near-copying broken source yields edit_f05=0.0 & low gleu, blocking lazy-copy bias.
        edit_quality = 0.55 * edit_f05 + 0.30 * gleu + 0.15 * grammar_score
        total = (
            vw.edit_quality * edit_quality
            + vw.preservation * preservation_score
            + vw.fluency * fluency_score
            + vw.format * format_score
        )
        # Hard safety gate 1: collapse if literal/meaning preservation fails
        if preservation_score < 0.25:
            total = min(total, preservation_score)
        # Hard safety gate 2: near-copy cap when source has known edits needed
        if source_text.strip() != ground_truth.strip():
            src_sim = SequenceMatcher(None, extracted.strip().lower(), source_text.strip().lower()).ratio()
            if src_sim > 0.96 and edit_f05 < 0.10:
                total *= 0.45
    else:
        w = weights or RewardWeights()
        total = (
            w.grammar * grammar_score
            + w.fluency * fluency_score
            + w.preservation * preservation_score
            + w.format * format_score
        )
        if preservation_score < 0.25:
            total = min(total, preservation_score)

    return RewardBreakdown(
        total=round(float(total), 6),
        grammar=round(float(grammar_score), 6),
        fluency=round(float(fluency_score), 6),
        preservation=round(float(preservation_score), 6),
        format=round(float(format_score), 6),
        extracted_text=extracted,
        grammar_defects=grammar_defects,
        style_penalties=style_penalties,
        language=lang,
        edit_f05=round(float(edit_f05), 6),
        gleu=round(float(gleu), 6),
    )


def compute_score_grammar_only(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Single-objective ablation: regex grammar (0.90) + format (0.10), no preservation gate."""
    _ = (data_source, ground_truth)
    extracted, format_score = _extract_revised(solution_str)
    if not extracted:
        return 0.0
    lang = (extra_info or {}).get("language") or _detect_language(extracted)
    grammar_score, _ = _score_grammar(extracted, lang)
    return round(float(0.90 * grammar_score + 0.10 * format_score), 6)


def compute_score_heuristic_gated(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Ablation A: regex grammar + fluency + preservation without Edit-F0.5/GLEU verifier."""
    _ = data_source
    return evaluate_writing_reward(
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        mode="heuristic_gated",
    ).total


def compute_score_verifiable_gated(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Ours: verifiable Edit-F0.5 + GLEU + lint + dual anti-hacking gates + anti-slop."""
    _ = data_source
    return evaluate_writing_reward(
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        mode="verifiable_gated",
    ).total


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """VeRL custom reward entry point returning a scalar reward in [0.0, 1.0]."""
    mode = os.environ.get("VERL_REWARD_MODE", "verifiable_gated").strip().lower()
    if mode == "grammar_only":
        return compute_score_grammar_only(data_source, solution_str, ground_truth, extra_info)
    if mode in {"heuristic_gated", "multi_objective"}:
        return compute_score_heuristic_gated(data_source, solution_str, ground_truth, extra_info)
    return compute_score_verifiable_gated(data_source, solution_str, ground_truth, extra_info)
