"""Neural-hybrid linguistic reward engine for VeRL GRPO on TorchTPU.

Moves beyond purely regex-based heuristics by combining two pretrained neural
linguistic evaluators on CPU workers with verifiable structural safety gates:

1. **Neural Syntactic Acceptability** (``textattack/roberta-base-CoLA``,
   Warstadt et al., TACL 2019): scores deep grammatical & syntactic acceptability
   $P(\\text{acceptable} \\mid y)$ and acceptability gain over the source sentence.
2. **Multilingual Neural Semantic Fidelity** (``intfloat/multilingual-e5-small``,
   Wang et al., 2024): scores dense semantic cosine similarity $\\cos(e(y), e(y^*))$
   and $\\cos(e(y), e(x))$ so meaning flips (e.g. "ridiculous" -> "amusing") are
   penalized while fluent paraphrases are preserved.
3. **Verifiable Edit + Anti-Hacking Layer** (``rewards/writing_reward.py``):
   exact number/code/URL retention, Edit-Span F0.5 + GLEU surgical edit anchoring,
   anti-slop & duplicate-sentence penalty, ``<revised>`` format compliance, and
   dual safety gates.

All neural models are lazy-loaded once per Ray worker process and support
pluggable mock scorers for deterministic, fast (>97% coverage) unit testing.
"""

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from rewards.writing_reward import (
    _compute_edit_f05_unit,
    _compute_gleu_unit,
    _detect_language,
    _extract_revised,
    _score_fluency,
    _score_grammar,
    _score_preservation,
)

logger = logging.getLogger(__name__)

COLA_MODEL_ID = os.environ.get("VERL_COLA_MODEL", "textattack/roberta-base-CoLA")
SEMANTIC_MODEL_ID = os.environ.get("VERL_SEMANTIC_MODEL", "intfloat/multilingual-e5-small")


@dataclass(frozen=True)
class NeuralRewardWeights:
    """Convex weights for the neural-hybrid multi-objective writing reward."""

    neural_grammar: float = 0.30
    semantic_fidelity: float = 0.30
    edit_anchoring: float = 0.20
    fluency: float = 0.10
    format: float = 0.10


@dataclass(frozen=True)
class NeuralRewardBreakdown:
    """Full breakdown of neural + verifiable sub-scores for logging and audits."""

    total: float
    cola_hyp: float
    cola_src: float
    neural_grammar: float
    semantic_sim: float
    preservation: float
    edit_anchoring: float
    fluency: float
    format: float
    extracted_text: str
    language: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _NeuralEvaluatorBundle:
    """Thread-safe lazy singleton holding RoBERTa-CoLA and Multilingual-E5 on CPU."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._cola_tok: Any = None
        self._cola_model: Any = None
        self._sem_tok: Any = None
        self._sem_model: Any = None
        self._torch: Any = None
        self._F: Any = None
        self._cola_cache: dict[str, float] = {}
        self._emb_cache: dict[str, Any] = {}

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            import torch
            import torch.nn.functional as F
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

            # Keep per-worker CPU threads modest so parallel Ray reward workers do not thrash
            torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 4)))
            self._torch = torch
            self._F = F

            logger.info("Loading neural grammaticality model: %s", COLA_MODEL_ID)
            self._cola_tok = AutoTokenizer.from_pretrained(COLA_MODEL_ID)
            self._cola_model = AutoModelForSequenceClassification.from_pretrained(COLA_MODEL_ID)
            self._cola_model.eval()

            logger.info("Loading neural semantic fidelity model: %s", SEMANTIC_MODEL_ID)
            self._sem_tok = AutoTokenizer.from_pretrained(SEMANTIC_MODEL_ID)
            self._sem_model = AutoModel.from_pretrained(SEMANTIC_MODEL_ID)
            self._sem_model.eval()

            self._initialized = True

    def score_cola(self, text: str) -> float:
        """Return syntactic acceptability probability P(acceptable | text) in [0, 1]."""
        key = text.strip()
        if not key:
            return 0.0
        cached = self._cola_cache.get(key)
        if cached is not None:
            return cached

        self._ensure_loaded()
        with self._torch.no_grad():
            enc = self._cola_tok(key, return_tensors="pt", truncation=True, max_length=256)
            logits = self._cola_model(**enc).logits[0]
            probs = self._F.softmax(logits, dim=-1)
            # CoLA label 1 = linguistically acceptable
            prob = float(probs[1].item()) if probs.numel() >= 2 else float(probs[0].item())

        if len(self._cola_cache) < 8192:
            self._cola_cache[key] = prob
        return prob

    def _embed_e5(self, text: str) -> Any:
        key = text.strip()
        cached = self._emb_cache.get(key)
        if cached is not None:
            return cached

        self._ensure_loaded()
        prefixed = f"passage: {key}"
        with self._torch.no_grad():
            enc = self._sem_tok(prefixed, return_tensors="pt", truncation=True, max_length=256)
            out = self._sem_model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = self._F.normalize(pooled, p=2, dim=-1)[0]

        if len(self._emb_cache) < 8192:
            self._emb_cache[key] = normed
        return normed

    def semantic_similarity(self, text_a: str, text_b: str) -> float:
        """Return normalized semantic cosine similarity in [0, 1] via multilingual-e5-small."""
        if not text_a.strip() or not text_b.strip():
            return 0.0
        va = self._embed_e5(text_a)
        vb = self._embed_e5(text_b)
        cos = float(self._torch.dot(va, vb).item())
        # E5 embeddings cluster in [0.70, 1.0] for related prose; rescale [0.65, 1.0] -> [0, 1]
        return max(0.0, min(1.0, (cos - 0.65) / 0.35))


_DEFAULT_BUNDLE = _NeuralEvaluatorBundle()


def evaluate_neural_hybrid_reward(
    solution_str: str,
    ground_truth: str | None = None,
    extra_info: dict[str, Any] | None = None,
    weights: NeuralRewardWeights | None = None,
    cola_scorer: Callable[[str], float] | None = None,
    semantic_scorer: Callable[[str, str], float] | None = None,
) -> NeuralRewardBreakdown:
    """Evaluate a rollout using neural CoLA + neural E5 semantic fidelity + verifiable gates."""
    extra = extra_info or {}
    source_text = extra.get("source_text") or extra.get("original_text")
    extracted, format_score = _extract_revised(solution_str)
    if not extracted:
        return NeuralRewardBreakdown(
            total=0.0,
            cola_hyp=0.0,
            cola_src=0.0,
            neural_grammar=0.0,
            semantic_sim=0.0,
            preservation=0.0,
            edit_anchoring=0.0,
            fluency=0.0,
            format=format_score,
            extracted_text="",
            language="en",
        )

    lang = extra.get("language") or _detect_language(extracted)
    rule_grammar, _ = _score_grammar(extracted, lang)
    fluency_score, _ = _score_fluency(extracted, lang)
    preservation_score = _score_preservation(extracted, ground_truth, source_text)

    cola_fn = cola_scorer or _DEFAULT_BUNDLE.score_cola
    sem_fn = semantic_scorer or _DEFAULT_BUNDLE.semantic_similarity

    # 1. Neural syntactic acceptability (RoBERTa-CoLA for EN, blended with deterministic lint)
    if lang == "en":
        cola_hyp = max(0.0, min(1.0, float(cola_fn(extracted))))
        cola_src = max(0.0, min(1.0, float(cola_fn(source_text)))) if source_text else cola_hyp
        # Reward both high absolute syntactic acceptability AND positive gain over broken source
        gain_bonus = max(0.0, min(1.0, 0.5 + 1.5 * (cola_hyp - cola_src)))
        neural_grammar = 0.65 * cola_hyp + 0.20 * gain_bonus + 0.15 * rule_grammar
    else:
        cola_hyp = rule_grammar
        cola_src = rule_grammar
        neural_grammar = rule_grammar

    # 2. Neural semantic fidelity (Multilingual-E5 against ground_truth + source, gated by literals)
    anchor_ref = ground_truth if (ground_truth and ground_truth.strip()) else source_text
    if anchor_ref:
        sim_ref = max(0.0, min(1.0, float(sem_fn(extracted, anchor_ref))))
        sim_src = max(0.0, min(1.0, float(sem_fn(extracted, source_text)))) if source_text else sim_ref
        semantic_sim = 0.70 * sim_ref + 0.30 * sim_src
    else:
        semantic_sim = 0.5
    combined_semantic = 0.55 * semantic_sim + 0.45 * preservation_score

    # 3. Surgical edit anchoring (blends smooth GLEU + Edit-F0.5 without hard zero-cliff collapse)
    if source_text and ground_truth and ground_truth.strip():
        edit_f05 = _compute_edit_f05_unit(source_text, extracted, ground_truth)
        gleu = _compute_gleu_unit(source_text, extracted, ground_truth)
        edit_anchoring = 0.55 * gleu + 0.45 * edit_f05
    else:
        edit_f05 = 0.0
        edit_anchoring = preservation_score

    w = weights or NeuralRewardWeights()
    total = (
        w.neural_grammar * neural_grammar
        + w.semantic_fidelity * combined_semantic
        + w.edit_anchoring * edit_anchoring
        + w.fluency * fluency_score
        + w.format * format_score
    )

    # Hard Safety Gate 1: collapse if literal or neural semantic preservation fails
    if preservation_score < 0.25 or semantic_sim < 0.30:
        total = min(total, min(preservation_score, semantic_sim))

    # Hard Safety Gate 2: block verbatim/near-verbatim lazy copy when source needs correction
    if source_text and ground_truth and source_text.strip() != ground_truth.strip():
        src_sim = SequenceMatcher(None, extracted.strip().lower(), source_text.strip().lower()).ratio()
        if src_sim > 0.97 and edit_f05 < 0.10:
            total *= 0.45

    return NeuralRewardBreakdown(
        total=round(float(max(0.0, min(1.0, total))), 6),
        cola_hyp=round(float(cola_hyp), 6),
        cola_src=round(float(cola_src), 6),
        neural_grammar=round(float(neural_grammar), 6),
        semantic_sim=round(float(semantic_sim), 6),
        preservation=round(float(preservation_score), 6),
        edit_anchoring=round(float(edit_anchoring), 6),
        fluency=round(float(fluency_score), 6),
        format=round(float(format_score), 6),
        extracted_text=extracted,
        language=lang,
    )


def compute_score_neural_hybrid(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """VeRL custom reward hook for Neural-Hybrid (CoLA + Multilingual-E5 + Verifiable Gates)."""
    _ = data_source
    return evaluate_neural_hybrid_reward(
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    ).total
