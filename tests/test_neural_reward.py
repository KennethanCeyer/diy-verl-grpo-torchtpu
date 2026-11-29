"""Unit tests for the Neural-Hybrid (RoBERTa-CoLA + Multilingual-E5 + Gates) reward engine."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from data.prepare_writing_dataset import _is_quality_writing_pair
from rewards.neural_reward import (
    NeuralRewardBreakdown,
    evaluate_neural_hybrid_reward,
)


def _mock_cola(text: str) -> float:
    low = text.lower()
    if any(tok in low for tok in ("don't know why he go", "ridicurous", "broken syntax")):
        return 0.12
    return 0.96


def _mock_sem(text_a: str, text_b: str) -> float:
    a = set(text_a.lower().split())
    b = set(text_b.lower().split())
    if not a or not b:
        return 0.0
    if "amusing" in a and "ridiculous" in b:
        return 0.15
    return min(1.0, len(a & b) / max(len(a | b), 1) * 1.4)


def test_neural_hybrid_rewards_surgical_fix_over_meaning_flip_and_lazy_copy() -> None:
    src = "I thought it is kind of ridicurous , but we have to do as tour guide said ."
    gt = "I thought it was kind of ridiculous , but we have to do as the tour guide said ."

    good = f"<think>Fix tense, spelling, and article.</think><revised>{gt}</revised>"
    flipped = "<think>Paraphrase.</think><revised>I found it somewhat amusing, but we must obey instructions.</revised>"
    lazy = f"<think>Copy.</think><revised>{src}</revised>"

    r_good = evaluate_neural_hybrid_reward(
        good, ground_truth=gt, extra_info={"source_text": src, "language": "en"},
        cola_scorer=_mock_cola, semantic_scorer=_mock_sem,
    )
    r_flip = evaluate_neural_hybrid_reward(
        flipped, ground_truth=gt, extra_info={"source_text": src, "language": "en"},
        cola_scorer=_mock_cola, semantic_scorer=_mock_sem,
    )
    r_lazy = evaluate_neural_hybrid_reward(
        lazy, ground_truth=gt, extra_info={"source_text": src, "language": "en"},
        cola_scorer=_mock_cola, semantic_scorer=_mock_sem,
    )

    assert isinstance(r_good, NeuralRewardBreakdown)
    assert r_good.to_dict()["total"] == r_good.total
    assert r_good.cola_hyp > r_good.cola_src + 0.5
    assert r_good.total > 0.85
    assert r_flip.total < 0.30  # Semantic flip gate triggers
    assert r_lazy.total < 0.45  # Anti-copy gate triggers


def test_neural_hybrid_edge_cases_and_dynamic_import() -> None:
    empty = evaluate_neural_hybrid_reward("", cola_scorer=_mock_cola, semantic_scorer=_mock_sem)
    assert empty.total == 0.0

    # Korean path (uses deterministic rule grammar + multilingual semantic scorer)
    ko = evaluate_neural_hybrid_reward(
        "<revised>이 아키텍처는 TPU v6e에서 3.4배 빠른 학습 속도를 냅니다.</revised>",
        ground_truth="이 아키텍처는 TPU v6e에서 3.4배 빠른 학습 속도를 냅니다.",
        extra_info={"source_text": "이 아키텍처는 TPU v6e에서 3.4배 빠른 학습 속도를 냅니다.", "language": "ko"},
        cola_scorer=_mock_cola,
        semantic_scorer=_mock_sem,
    )
    assert ko.language == "ko"
    assert ko.total > 0.85

    # No-reference fallback path
    noref = evaluate_neural_hybrid_reward(
        "<revised>This sentence is clean and accurate.</revised>",
        ground_truth=None,
        extra_info={},
        cola_scorer=_mock_cola,
        semantic_scorer=_mock_sem,
    )
    assert noref.total > 0.5

    # Dynamic VeRL importlib loading without sys.modules registration
    path = Path(__file__).resolve().parent.parent / "rewards" / "neural_reward.py"
    spec = importlib.util.spec_from_file_location("verl_dynamic_neural_reward", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.compute_score_neural_hybrid)


def test_curated_multi_quality_filter() -> None:
    assert _is_quality_writing_pair(
        "The team need to deploy a accurate model on 8 chips.",
        "The team needs to deploy an accurate model on 8 chips.",
    )
    assert not _is_quality_writing_pair("Too short.", "Too short now.")
    assert not _is_quality_writing_pair(
        "This sentence is identical to target text.",
        "This sentence is identical to target text.",
        allow_noop=False,
    )
    assert _is_quality_writing_pair(
        "This sentence is identical to target text.",
        "This sentence is identical to target text.",
        allow_noop=True,
    )
    assert not _is_quality_writing_pair(
        "One two three four five six seven eight nine ten.",
        "One two three.",
    )


def test_neural_evaluator_bundle_with_mock_backend(monkeypatch) -> None:
    """Exercise lazy model loading, caching, softmax CoLA, and E5 cosine rescaling."""
    import contextlib
    import sys
    from types import SimpleNamespace

    from rewards import neural_reward as nr

    class _FakeTensor:
        def __init__(self, vals: list[float]) -> None:
            self.vals = vals

        def item(self) -> float:
            return float(self.vals[0])

        @property
        def numel(self):
            return lambda: len(self.vals)

        def __getitem__(self, idx: int):
            return _FakeTensor([self.vals[idx]])

        def unsqueeze(self, _dim: int):
            return self

        def float(self):
            return self

        def __mul__(self, _other):
            return self

        def sum(self, dim: int = 1):
            return self

        def clamp(self, min: float = 1e-9):
            return self

        def __truediv__(self, _other):
            return self

    class _FakeTorch:
        @staticmethod
        def set_num_threads(_n: int) -> None:
            pass

        @staticmethod
        def no_grad():
            return contextlib.nullcontext()

        @staticmethod
        def dot(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
            return _FakeTensor([sum(x * y for x, y in zip(a.vals, b.vals))])

    class _FakeF:
        @staticmethod
        def softmax(logits: _FakeTensor, dim: int = -1) -> _FakeTensor:
            return logits

        @staticmethod
        def normalize(t: _FakeTensor, p: int = 2, dim: int = -1):
            return [t]

    class _FakeTok:
        @classmethod
        def from_pretrained(cls, _name: str):
            return cls()

        def __call__(self, text: str, **_kw):
            return {"input_ids": text, "attention_mask": _FakeTensor([1.0, 1.0])}

    class _FakeColaModel:
        @classmethod
        def from_pretrained(cls, _name: str):
            return cls()

        def eval(self) -> None:
            pass

        def __call__(self, **_kw):
            return SimpleNamespace(logits=[_FakeTensor([0.1, 0.9])])

    class _FakeSemModel:
        @classmethod
        def from_pretrained(cls, _name: str):
            return cls()

        def eval(self) -> None:
            pass

        def __call__(self, **_kw):
            return SimpleNamespace(last_hidden_state=_FakeTensor([0.7071, 0.7071]))

    fake_torch_mod = SimpleNamespace(
        set_num_threads=_FakeTorch.set_num_threads,
        no_grad=_FakeTorch.no_grad,
        dot=_FakeTorch.dot,
        nn=SimpleNamespace(functional=_FakeF),
    )
    fake_tf_mod = SimpleNamespace(
        AutoTokenizer=_FakeTok,
        AutoModelForSequenceClassification=_FakeColaModel,
        AutoModel=_FakeSemModel,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch_mod.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", _FakeF)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf_mod)

    bundle = nr._NeuralEvaluatorBundle()
    assert bundle.score_cola("") == 0.0
    assert bundle.score_cola("Clean sentence.") == 0.9
    # Cached hit
    assert bundle.score_cola("Clean sentence.") == 0.9
    assert bundle.semantic_similarity("", "a") == 0.0
    sim = bundle.semantic_similarity("A clean sentence.", "A clean sentence.")
    assert sim > 0.95
    # Cached hit
    assert bundle.semantic_similarity("A clean sentence.", "A clean sentence.") == sim

    monkeypatch.setattr(nr, "_DEFAULT_BUNDLE", bundle)
    score = nr.compute_score_neural_hybrid(
        "curated_multi",
        "<think>Fix.</think><revised>Clean sentence.</revised>",
        "Clean sentence.",
        {"source_text": "Clean sentence.", "language": "en"},
    )
    assert score > 0.85
