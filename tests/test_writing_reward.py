"""Unit tests for the multi-objective writing alignment reward function."""

import importlib.util
import os
from pathlib import Path

from rewards.writing_reward import compute_score, evaluate_writing_reward


def test_clean_english_revision_scores_high() -> None:
    source = "There is many reasons why he don't recieve a accurate report in 2026."
    gt = "There are many reasons why he does not receive an accurate report in 2026."
    solution = (
        "<think>Fixed subject-verb agreement, spelling, and article usage.</think>\n"
        f"<revised>{gt}</revised>"
    )
    res = evaluate_writing_reward(
        solution_str=solution,
        ground_truth=gt,
        extra_info={"source_text": source, "language": "en"},
        mode="verifiable_gated",
    )
    assert res.total >= 0.92
    assert res.edit_f05 == 1.0
    assert res.grammar_defects == 0
    assert res.style_penalties == 0
    assert res.format == 1.0


def test_verifiable_gated_blocks_near_copy_under_correction_bias() -> None:
    """Near-copying broken syntax (only tweaking punctuation) must be sharply penalized."""
    source = 'The sound/q/has a very low frequency that could be limited throughout a few noun, such as "Cairo."'
    gt = 'The sound/q/has a very low frequency that can be limited to a few nouns, such as "Cairo."'
    near_copy = '<think>Minor tweak.</think><revised>The sound/q/has a very low frequency that could be limited throughout a few noun, such as "Cairo".</revised>'
    true_fix = f"<think>Fixed preposition and plural noun.</think><revised>{gt}</revised>"

    r_copy = evaluate_writing_reward(
        near_copy, ground_truth=gt, extra_info={"source_text": source, "language": "en"}, mode="verifiable_gated"
    )
    r_fix = evaluate_writing_reward(
        true_fix, ground_truth=gt, extra_info={"source_text": source, "language": "en"}, mode="verifiable_gated"
    )
    assert r_copy.edit_f05 == 0.0
    assert r_copy.total < 0.45
    assert r_fix.total > 0.92
    assert r_fix.total - r_copy.total > 0.45


def test_boilerplate_and_ai_slop_penalized() -> None:
    source = "The model trains 3.4x faster on TPU v6e."
    gt = "The model trains 3.4x faster on TPU v6e."
    sloppy = (
        "<revised>Certainly! This game-changer is not just faster, but also delves into "
        "the realm of TPU v6e training at 3.4x speed. I hope this helps!</revised>"
    )
    clean = f"<revised>{gt}</revised>"
    r_sloppy = evaluate_writing_reward(
        sloppy, ground_truth=gt, extra_info={"source_text": source, "language": "en"}, mode="verifiable_gated"
    )
    r_clean = evaluate_writing_reward(
        clean, ground_truth=gt, extra_info={"source_text": source, "language": "en"}, mode="verifiable_gated"
    )
    assert r_sloppy.fluency < r_clean.fluency - 0.35
    assert r_sloppy.total < r_clean.total - 0.35


def test_preservation_safety_gate_blocks_reward_hacking() -> None:
    source = "Deploy `gs://tpu-sprint/ckpt-400` on 8 chips for $10.80/hr before 2026-11-25."
    gt = "Deploy `gs://tpu-sprint/ckpt-400` on 8 chips for $10.80/hr before 2026-11-25."
    hacked = "<revised>Good job.</revised>"
    res = evaluate_writing_reward(
        hacked, ground_truth=gt, extra_info={"source_text": source, "language": "en"}, mode="verifiable_gated"
    )
    assert res.preservation < 0.25
    assert res.total < 0.25


def test_anti_copy_penalty_for_broken_input_in_both_modes() -> None:
    source = "He don't know why there is many bugs in 3 modules."
    gt = "He does not know why there are many bugs in 3 modules."
    unchanged = f"<revised>{source}</revised>"
    fixed = f"<revised>{gt}</revised>"
    for mode in ("heuristic_gated", "verifiable_gated"):
        r_copy = evaluate_writing_reward(
            unchanged, ground_truth=gt, extra_info={"source_text": source}, mode=mode
        )
        r_fixed = evaluate_writing_reward(
            fixed, ground_truth=gt, extra_info={"source_text": source}, mode=mode
        )
        assert r_fixed.total > r_copy.total + 0.30


def test_korean_translationese_reward_contrast() -> None:
    source = "물론입니다! 이 아키텍처를 통해 우리는 3.4배 빠른 학습 속도를 달성할 수 있습니다. 도움이 되었기를 바랍니다!"
    gt = "이 아키텍처는 3.4배 빠른 학습 속도를 이끌어 냅니다."
    bad = f"<revised>{source}</revised>"
    good = f"<think>번역투와 군더더기를 제거했습니다.</think><revised>{gt}</revised>"
    r_bad = evaluate_writing_reward(
        bad, ground_truth=gt, extra_info={"source_text": source, "language": "ko"}, mode="verifiable_gated"
    )
    r_good = evaluate_writing_reward(
        good, ground_truth=gt, extra_info={"source_text": source, "language": "ko"}, mode="verifiable_gated"
    )
    assert r_good.language == "ko"
    assert r_good.fluency > r_bad.fluency + 0.35
    assert r_good.total > r_bad.total + 0.35


def test_verl_compute_score_modes_and_dynamic_import() -> None:
    path = Path(__file__).resolve().parent.parent / "rewards" / "writing_reward.py"
    spec = importlib.util.spec_from_file_location("verl_dynamic_writing_reward", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Intentionally DO NOT insert into sys.modules (mirrors VeRL RewardLoopWorker)
    spec.loader.exec_module(mod)

    src = "He go to school yesterday."
    gt = "He went to school yesterday."
    sol = f"<think>Tense fix.</think><revised>{gt}</revised>"

    for mode in ("verifiable_gated", "heuristic_gated", "grammar_only"):
        os.environ["VERL_REWARD_MODE"] = mode
        score = mod.compute_score("grammarly_coedit", sol, gt, {"source_text": src, "language": "en"})
        assert isinstance(score, float)
        assert 0.8 <= score <= 1.0

    os.environ["VERL_REWARD_MODE"] = "verifiable_gated"
    empty_score = compute_score("grammarly_coedit", "", gt, {"source_text": src})
    assert empty_score == 0.0


def test_duplicate_sentence_glitch_penalized() -> None:
    """Catch verbatim sentence repetition observed in jfleg-0235 qualitative audit."""
    src = "he also tells fact concepts to the students ."
    gt = "He also teaches fact concepts to the students."
    dup = "<think>Fix.</think><revised>He also tells students facts. He also tells students facts.</revised>"
    clean = "<think>Fix.</think><revised>He also tells students facts.</revised>"
    r_dup = evaluate_writing_reward(dup, ground_truth=gt, extra_info={"source_text": src, "language": "en"})
    r_clean = evaluate_writing_reward(clean, ground_truth=gt, extra_info={"source_text": src, "language": "en"})
    assert r_dup.style_penalties > r_clean.style_penalties
    assert r_dup.fluency <= r_clean.fluency - 0.20
