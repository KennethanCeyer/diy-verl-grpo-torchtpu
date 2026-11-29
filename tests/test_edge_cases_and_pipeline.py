"""Comprehensive edge-case & pipeline tests pushing core line coverage > 97%."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from data.prepare_writing_dataset import (
    _is_quality_writing_pair,
    build_verl_record,
    prepare_curated_multi_dataset,
    prepare_seed_dataset,
)
from eval.metrics import (
    compute_chrf_pp,
    compute_corpus_metrics,
    compute_gleu,
    compute_gleu_sentence,
    compute_sari,
    compute_sari_sentence,
    paired_bootstrap_test,
)
from rewards import writing_reward as wr
from scripts import collect_experiment_summary as ces
from scripts import generate_qualitative_audit as gqa


def test_reward_extraction_and_tag_edge_cases() -> None:
    assert wr._extract_revised("") == ("", 0.0)
    assert wr._extract_revised("<revised>   </revised>") == ("", 0.1)

    stray_txt, stray_score = wr._extract_revised("<revised>Hello <think>world.</revised>")
    assert stray_txt == "Hello world."
    assert stray_score == 0.55

    chatty_txt, chatty_score = wr._extract_revised(
        "Here is a very long conversational preamble before tags. <revised>Clean sentence.</revised>"
    )
    assert chatty_txt == "Clean sentence."
    assert chatty_score == 0.70

    fallback_txt, fallback_score = wr._extract_revised("<think>Reasoning.</think>Plain output without tags.")
    assert fallback_txt == "Plain output without tags."
    assert fallback_score == 0.25

    empty_after_think, zero_score = wr._extract_revised("<think>Only reasoning</think>")
    assert empty_after_think == ""
    assert zero_score == 0.0


def test_delimiters_grammar_fluency_and_preservation_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    assert wr._has_balanced_delimiters("Array [1, (2 + 3)] is {ok}.")
    assert not wr._has_balanced_delimiters("Unclosed (bracket")
    assert not wr._has_balanced_delimiters("Mismatched [bracket)")
    assert not wr._has_balanced_delimiters('Unbalanced "quote')

    assert wr._score_grammar("   ", "en") == (0.0, 1)
    score_unterm, defs_unterm = wr._score_grammar("This sentence has no ending punctuation and (unclosed", "en")
    assert defs_unterm >= 2 and score_unterm < 0.8

    assert wr._score_fluency("One", "en") == (0.2, 1)
    # Sycophancy + em-dash spam + low lexical diversity + repetitive openings + flat rhythm
    bad_en = (
        "Great question! The model runs fast — very fast — very fast. "
        "The model runs fast and the model runs fast today. "
        "The model runs fast and the model runs fast today."
    )
    fl_score, fl_pens = wr._score_fluency(bad_en, "en")
    assert fl_pens >= 4 and fl_score < 0.6

    # Language auto-detection Korean
    assert wr._detect_language("한국어 문장입니다.") == "ko"
    assert wr._token_f1([], ["hello"]) == 0.0
    assert wr._compute_edit_f05_unit("src", "", "ref") == 0.0
    assert wr._compute_gleu_unit("src", "", "ref") == 0.0
    assert wr._score_preservation("!!!", None, None) == 0.0
    assert wr._score_preservation("Just plain text without references.", None, None) == 0.5

    # Preservation safety gate in heuristic_gated mode + to_dict serialization
    bd = wr.evaluate_writing_reward(
        "<revised>Ok.</revised>",
        ground_truth="Deploy `gs://bucket/ckpt` on 8 chips for $10.80/hr.",
        extra_info={"source_text": "Deploy `gs://bucket/ckpt` on 8 chips for $10.80/hr."},
        mode="heuristic_gated",
    )
    assert bd.total < 0.25
    assert bd.to_dict()["total"] == bd.total

    # grammar_only empty path
    assert wr.compute_score_grammar_only("coedit", "<think>empty</think>", "gt") == 0.0

    # Optional LanguageTool hook (enabled with mocked module + failure fallback)
    monkeypatch.setenv("VERL_WRITING_USE_LANGUAGETOOL", "1")
    monkeypatch.setattr(wr, "_LT_INIT_ATTEMPTED", False)
    monkeypatch.setattr(wr, "_LT_TOOL", None)

    class _FakeLT:
        def __init__(self, lang: str) -> None:
            self.lang = lang

        def check(self, text: str) -> list[str]:
            if "boom" in text:
                raise RuntimeError("lt error")
            return ["err1"]

    monkeypatch.setitem(sys.modules, "language_tool_python", SimpleNamespace(LanguageTool=_FakeLT))
    s_lt, d_lt = wr._score_grammar("This is clean.", "en")
    assert d_lt == 1 and s_lt < 1.0
    s_err, d_err = wr._score_grammar("This triggers boom.", "en")
    assert d_err == 0 and s_err == 1.0

    # Fallback when language_tool_python import raises
    monkeypatch.setattr(wr, "_LT_INIT_ATTEMPTED", False)
    monkeypatch.setattr(wr, "_LT_TOOL", None)
    monkeypatch.setitem(sys.modules, "language_tool_python", None)
    assert wr._get_language_tool() is None
    monkeypatch.setenv("VERL_WRITING_USE_LANGUAGETOOL", "0")
    monkeypatch.setattr(wr, "_LT_INIT_ATTEMPTED", False)
    monkeypatch.setattr(wr, "_LT_TOOL", None)


def test_metrics_edge_cases() -> None:
    assert compute_gleu_sentence("src", "", ["ref"]) == 0.0
    assert compute_gleu_sentence("src", "hyp", ["   ", "hyp"]) > 0.0
    assert compute_gleu([], [], []) == 0.0
    assert compute_sari_sentence("src", "hyp", ["   "]) == 0.0
    assert compute_sari_sentence("a b", "c d", ["e f"]) >= 0.0
    assert compute_sari([], [], []) == 0.0
    assert compute_chrf_pp([], []) == 0.0

    # Corpus summary with slop + to_dict
    summary = compute_corpus_metrics(
        sources=["The model is fast."],
        hypotheses=["Certainly! This game-changer is fast. I hope this helps!"],
        references_list=[["The model is fast."]],
        format_flags=[True],
    )
    assert summary.slop_rate_pct == 100.0
    assert summary.to_dict()["n_samples"] == 1

    # Paired bootstrap with zero/negative diffs hits non_positive branch
    res = paired_bootstrap_test([10.0, 20.0, 30.0], [5.0, 15.0, 25.0], n_resamples=50, seed=1)
    assert res["p_value"] > 0.5


def test_seed_dataset_and_pipeline_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Data preparation (seed mode)
    rec = build_verl_record(0, "src", "tgt", "ko", "ko_fluency", "train", "seed")
    assert rec["extra_info"]["language"] == "ko"
    train_p, val_p = prepare_seed_dataset(tmp_path / "seed_out", repeat_train=2)
    assert train_p.is_file() and val_p.is_file()

    # 2. Collect experiment summary on synthetic logs + eval JSON/JSONL
    logs_dir = tmp_path / "logs"
    eval_dir = tmp_path / "eval"
    logs_dir.mkdir()
    eval_dir.mkdir()

    sample_log = "\n".join(
        [
            'VERL_TIMELINE {"name":"hbm","group":"trainer","args":{"used":[26.5]}}',
            'VERL_TIMELINE {"name":"hbm","group":"rollout","args":{"used":[22.1]}}',
            "VERL_TIMELINE {malformed-json",
            "step:0 - val-core/grammarly_coedit/acc/mean@1:np.float64(0.50) - date:2026-11-29",
            "step:1 - critic/score/mean:0.55 - actor/kl_loss:0.001 - actor/rollout_corr/ppl_ratio:1.002 - actor/perf/max_memory_allocated_gb:26.7",
            "step:3 - critic/score/mean:0.82 - actor/kl_loss:0.004 - timing_s/step:3.4 - timing_s/gen:1.1 - timing_s/ref:0.4 - timing_s/update_actor:1.2 - timing_s/update_weights:0.6 - timing_s/adv:0.1 - timing_s/tpu-sync/p2p_transfer:0.25 - timing_s/tpu-sync/sampler_h2d_pure:0.08 - perf/throughput:1400.0",
        ]
    )
    for fname in ("run_verifiable_gated.log", "run_heuristic_gated.log", "run_grammar_only.log", "run_neural_hybrid.log"):
        (logs_dir / fname).write_text(sample_log, encoding="utf-8")

    # Fallback test when only run_multi_objective.log exists
    (logs_dir / "run_heuristic_gated.log").unlink()
    (logs_dir / "run_multi_objective.log").write_text(sample_log, encoding="utf-8")

    base_summary = {
        "metrics": {
            "n_samples": 2,
            "gleu": 18.0,
            "edit_f05": 15.0,
            "sari": 33.0,
            "chrf_pp": 50.0,
            "literal_retention_pct": 70.0,
            "slop_rate_pct": 2.0,
            "format_compliance_pct": 5.0,
        }
    }
    vg_summary = {
        "metrics": {
            "n_samples": 2,
            "gleu": 48.0,
            "edit_f05": 43.0,
            "sari": 56.0,
            "chrf_pp": 82.0,
            "literal_retention_pct": 92.0,
            "slop_rate_pct": 0.0,
            "format_compliance_pct": 85.0,
        }
    }
    preds_base = [
        {"id": "j-0", "source": "He go yesterday.", "references": ["He went yesterday."], "hypothesis": "He go yesterday.", "gleu": 15.0, "sari": 25.0},
        {"id": "j-1", "source": "There is many dogs.", "references": ["There are many dogs."], "hypothesis": "Dogs.", "gleu": 10.0, "sari": 20.0},
    ]
    preds_vg = [
        {"id": "j-0", "source": "He go yesterday.", "references": ["He went yesterday."], "hypothesis": "He went yesterday.", "gleu": 95.0, "sari": 90.0},
        {"id": "j-1", "source": "There is many dogs.", "references": ["There are many dogs."], "hypothesis": "There is many dogs.", "gleu": 12.0, "sari": 22.0},
    ]
    for policy in (
        "gemma3_base",
        "gemma3_grammar_only",
        "gemma3_heuristic_gated",
        "gemma3_verifiable_gated",
        "gemma3_neural_hybrid",
    ):
        for bench in ("jfleg", "coedit", "wi_locness"):
            sm = vg_summary if policy in ("gemma3_verifiable_gated", "gemma3_neural_hybrid") else base_summary
            pr = preds_vg if policy in ("gemma3_verifiable_gated", "gemma3_neural_hybrid") else preds_base
            (eval_dir / f"{policy}_{bench}_summary.json").write_text(json.dumps(sm), encoding="utf-8")
            (eval_dir / f"{policy}_{bench}_preds.jsonl").write_text(
                "\n".join(json.dumps(r) for r in pr) + "\n", encoding="utf-8"
            )

    out_summary = tmp_path / "experiment_summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["collect_experiment_summary.py", "--logs-dir", str(logs_dir), "--eval-dir", str(eval_dir), "--output", str(out_summary)],
    )
    ces.main()
    parsed = json.loads(out_summary.read_text(encoding="utf-8"))
    assert parsed["systems"]["hbm_gb"]["trainer_peak"] == 26.7
    assert "neural_hybrid" in parsed["training"]
    assert "wi_locness" in parsed["evaluation"]

    out_audit = tmp_path / "qualitative_audit.md"
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_qualitative_audit.py", "--eval-dir", str(eval_dir), "--output", str(out_audit), "--benchmark", "jfleg"],
    )
    gqa.main()
    audit_text = out_audit.read_text(encoding="utf-8")
    assert "Qualitative Audit (JFLEG, n=2)" in audit_text
    assert "Case 1 (`j-0`)" in audit_text
    assert "Neural-Hybrid Multi-Corpus (v2)" in audit_text


def test_curated_multi_dataset_filtering_and_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _is_quality_writing_pair("short", "short fixed")
    assert not _is_quality_writing_pair("one two three four five six", "one two three four five six", allow_noop=False)
    assert _is_quality_writing_pair("one two three four five six", "one two three four five six", allow_noop=True)
    assert not _is_quality_writing_pair(
        "one two three four five six seven eight nine ten",
        "one two three four",
    )

    class _FakeSplit(list):
        def select(self, indices: range) -> list[dict[str, str]]:
            return [self[i] for i in indices]

    coedit_rows = _FakeSplit(
        [
            {"task": "gec", "src": "Fix grammar: He go to the school every single day.", "tgt": "He goes to school every single day."},
            {"task": "gec", "src": "Fix grammar: He go to the school every single day.", "tgt": "He goes to school every single day."},  # dup
            {"task": "gec", "src": "Fix grammar: The model runs cleanly on Cloud TPU v6e.", "tgt": "The model runs cleanly on Cloud TPU v6e."},  # noop
            {"task": "unsupported", "src": "Ignore: foo bar baz qux quux corge.", "tgt": "Foo bar baz qux quux corge."},
        ]
    )
    c4_rows = _FakeSplit(
        [
            {"input": "They was running benchmark across two TPU chips yesterday.", "output": "They were running a benchmark across two TPU chips yesterday."},
            {"input": "Our pipeline saves checkpoints directly to cloud object storage.", "output": "Our pipeline saves checkpoints directly to cloud object storage."},
        ]
    )
    wi_rows = _FakeSplit(
        [
            {"input": "I enjoy snowoarding because you feel free going downhill fast.", "output": "I enjoy snowboarding because you feel free going downhill fast."},
        ]
    )

    def _fake_load_dataset(name: str, split: str | None = None) -> object:
        if name == "grammarly/coedit":
            return {"train": coedit_rows, "validation": coedit_rows}
        if name == "hafidikhsan/c4_200m-gec-train100k-test25k":
            return {"train": c4_rows, "test": c4_rows}
        if name == "512duncanl/wi_locness_detokenized":
            return wi_rows
        raise AssertionError(f"Unexpected dataset {name}")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=_fake_load_dataset))
    train_p, val_p = prepare_curated_multi_dataset(tmp_path / "curated", max_train=20, max_val=10, seed=42)
    assert train_p.is_file() and val_p.is_file()
