"""Automated Quality Gate for diy-verl-grpo-torchtpu.

Validates code hygiene, unit tests, silent specs/ git exclusion, experiment log &
evaluation provenance, quantitative improvement & anti-reward-hacking gates,
and blog asset / build integrity.

Usage:
    # Code-only gate (before/during TPU runs):
    uv run python scripts/quality_gate.py --stage code

    # Full experiment + provenance + anti-hacking gate:
    uv run python scripts/quality_gate.py --stage experiment

    # Full release gate (code + experiment + blog.sungmin.me):
    uv run python scripts/quality_gate.py --stage all --blog-dir ~/blog.sungmin.me
"""

from __future__ import annotations

import argparse
import json
import py_compile
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_LOGS = (
    "run_verifiable_gated.log",
    "run_heuristic_gated.log",
    "run_grammar_only.log",
    "run_neural_hybrid.log",
)

REQUIRED_POLICIES = (
    "gemma3_base",
    "gemma3_grammar_only",
    "gemma3_heuristic_gated",
    "gemma3_verifiable_gated",
    "gemma3_neural_hybrid",
)

REQUIRED_BENCHMARKS = ("jfleg", "wi_locness", "coedit")

REQUIRED_BLOG_IMAGES = (
    "disaggregated-architecture-ko.png",
    "disaggregated-architecture-en.png",
    "reward-pipeline-ko.png",
    "reward-pipeline-en.png",
    "training-reward-dynamics-ko.png",
    "training-reward-dynamics-en.png",
    "canonical-eval-benchmark-ko.png",
    "canonical-eval-benchmark-en.png",
    "reward-hacking-tradeoff-ko.png",
    "reward-hacking-tradeoff-en.png",
    "torchtpu-step-profiling-ko.png",
    "torchtpu-step-profiling-en.png",
    "weight-sync-comparison-ko.png",
    "weight-sync-comparison-en.png",
    "multichip-scaling-ko.png",
    "multichip-scaling-en.png",
    "long-horizon-8b-ko.png",
    "long-horizon-8b-en.png",
    "official-tpu-v6e-host.png",
)


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


def _check_python_syntax() -> GateCheck:
    py_files = [
        p
        for folder in ("rewards", "eval", "plugins", "data", "scripts", "tests")
        for p in sorted((REPO_ROOT / folder).glob("*.py"))
    ]
    errors: list[str] = []
    for path in py_files:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{path.relative_to(REPO_ROOT)}: {exc.msg}")
    if errors:
        return GateCheck("python_syntax", False, "; ".join(errors))
    return GateCheck("python_syntax", True, f"Compiled {len(py_files)} Python files cleanly")


def _check_pytest() -> GateCheck:
    proc = subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "pytest",
            "--with",
            "pytest-cov",
            "pytest",
            "-q",
            "--cov=rewards",
            "--cov=eval.metrics",
            "--cov=scripts.collect_experiment_summary",
            "--cov=scripts.generate_qualitative_audit",
            "--cov-fail-under=97",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    summary = lines[-1] if lines else "no output"
    return GateCheck("unit_tests_and_cov_97", proc.returncode == 0, summary)


def _check_specs_silent_ignore() -> GateCheck:
    exclude_path = REPO_ROOT / ".git" / "info" / "exclude"
    if not exclude_path.exists():
        return GateCheck("specs_silent_ignore", False, ".git/info/exclude not found")
    lines = [ln.strip() for ln in exclude_path.read_text(encoding="utf-8").splitlines()]
    has_rule = "specs/" in lines or "specs" in lines
    proc = subprocess.run(
        ["git", "status", "--porcelain", "specs"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    tracked_or_untracked = proc.stdout.strip()
    passed = has_rule and not tracked_or_untracked
    detail = "specs/ excluded via .git/info/exclude and invisible to git" if passed else f"rule={has_rule}, status={tracked_or_untracked!r}"
    return GateCheck("specs_silent_ignore", passed, detail)


def _check_ruff() -> GateCheck:
    proc = subprocess.run(
        ["uv", "run", "--with", "ruff", "ruff", "check", "rewards", "eval", "data", "scripts", "tests"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    summary = "0 lint errors across rewards/eval/data/scripts/tests" if proc.returncode == 0 else proc.stdout.strip().splitlines()[-1]
    return GateCheck("ruff_clean_code", proc.returncode == 0, summary)


def run_code_gates() -> list[GateCheck]:
    return [
        _check_python_syntax(),
        _check_ruff(),
        _check_pytest(),
        _check_specs_silent_ignore(),
    ]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_experiment_gates(results_dir: Path) -> list[GateCheck]:
    checks: list[GateCheck] = []
    logs_dir = results_dir / "logs"
    eval_dir = results_dir / "eval"
    summary_path = results_dir / "experiment_summary.json"

    missing_logs = [name for name in REQUIRED_LOGS if not (logs_dir / name).is_file() or (logs_dir / name).stat().st_size == 0]
    checks.append(
        GateCheck(
            "training_logs_present",
            not missing_logs,
            f"All {len(REQUIRED_LOGS)} GRPO training logs present" if not missing_logs else f"Missing/empty: {', '.join(missing_logs)}",
        )
    )

    missing_evals: list[str] = []
    for policy in REQUIRED_POLICIES:
        for bench in REQUIRED_BENCHMARKS:
            for ext in ("summary.json", "preds.jsonl"):
                fname = f"{policy}_{bench}_{ext}"
                fpath = eval_dir / fname
                if not fpath.is_file() or fpath.stat().st_size == 0:
                    missing_evals.append(fname)
    total_evals = len(REQUIRED_POLICIES) * len(REQUIRED_BENCHMARKS) * 2
    checks.append(
        GateCheck(
            "canonical_eval_artifacts",
            not missing_evals,
            f"All {total_evals} eval artifacts ({len(REQUIRED_POLICIES)} policies x {len(REQUIRED_BENCHMARKS)} benchmarks x summary+preds) present"
            if not missing_evals
            else f"Missing: {', '.join(missing_evals[:6])}{'...' if len(missing_evals) > 6 else ''}",
        )
    )

    if not summary_path.is_file():
        checks.append(GateCheck("experiment_summary", False, f"Missing {summary_path}"))
        return checks

    summary = _load_json(summary_path)
    jfleg = summary["evaluation"]["jfleg"]
    coedit = summary["evaluation"]["coedit"]
    base = jfleg["base"]
    go = jfleg["grammar_only"]
    hg = jfleg["heuristic_gated"]
    vg = jfleg["verifiable_gated"]

    # Best multi-objective gated policy on unseen JFLEG
    best = hg if hg["gleu"] >= vg["gleu"] else vg
    best_name = "heuristic_gated" if best is hg else "verifiable_gated"

    gleu_gain = best["gleu"] - base["gleu"]
    f05_gain = best["edit_f05"] - base["edit_f05"]
    sari_gain = best["sari"] - base["sari"]
    chrf_gain = best["chrf_pp"] - base["chrf_pp"]
    beats_base = gleu_gain >= 20.0 and f05_gain >= 20.0 and sari_gain >= 15.0 and chrf_gain >= 20.0
    checks.append(
        GateCheck(
            "jfleg_beats_base",
            beats_base,
            f"Best ({best_name}): GLEU {gleu_gain:+.2f}, Edit-F0.5 {f05_gain:+.2f}, SARI {sari_gain:+.2f}, chrF++ {chrf_gain:+.2f}",
        )
    )

    sig_key = "jfleg_heuristic_vs_base" if best is hg else "jfleg_verifiable_vs_base"
    sig = summary["significance"][sig_key]
    sig_ok = sig["gleu"]["p_value"] < 0.01 and sig["sari"]["p_value"] < 0.01
    checks.append(
        GateCheck(
            "paired_bootstrap_significance",
            sig_ok,
            f"{sig_key}: GLEU p={sig['gleu']['p_value']:.4f}, SARI p={sig['sari']['p_value']:.4f}",
        )
    )

    both_beat_go = (
        hg["edit_f05"] > go["edit_f05"] + 20.0
        and vg["edit_f05"] > go["edit_f05"] + 20.0
        and coedit["heuristic_gated"]["literal_retention_pct"] > coedit["grammar_only"]["literal_retention_pct"]
        and coedit["verifiable_gated"]["literal_retention_pct"] > coedit["grammar_only"]["literal_retention_pct"]
    )
    checks.append(
        GateCheck(
            "gated_policies_beat_grammar_only",
            both_beat_go,
            f"JFLEG Edit-F0.5: MultiObj={hg['edit_f05']:.2f}, Verifiable={vg['edit_f05']:.2f} vs GrammarOnly={go['edit_f05']:.2f}; "
            f"CoEdIT Retention: {coedit['heuristic_gated']['literal_retention_pct']:.1f}%/{coedit['verifiable_gated']['literal_retention_pct']:.1f}% vs {coedit['grammar_only']['literal_retention_pct']:.1f}%",
        )
    )

    hygiene_ok = best["slop_rate_pct"] <= 2.0 and best["format_compliance_pct"] >= 90.0
    checks.append(
        GateCheck(
            "slop_and_format_hygiene",
            hygiene_ok,
            f"{best_name}: Slop={best['slop_rate_pct']:.2f}% (<=2%), Format={best['format_compliance_pct']:.2f}% (>=90%)",
        )
    )

    return checks


def run_blog_gates(blog_dir: Path) -> list[GateCheck]:
    checks: list[GateCheck] = []
    slug = "verl-grpo-torchtpu-writing-alignment"
    img_dir = blog_dir / "public" / "images" / "posts" / slug

    missing_imgs = [name for name in REQUIRED_BLOG_IMAGES if not (img_dir / name).is_file()]
    checks.append(
        GateCheck(
            "blog_images_present",
            not missing_imgs,
            f"All {len(REQUIRED_BLOG_IMAGES)} KO/EN blog PNG assets present"
            if not missing_imgs
            else f"Missing: {', '.join(missing_imgs)}",
        )
    )

    for lang in ("ko", "en"):
        post_path = blog_dir / "src" / "posts" / lang / f"{slug}.md"
        if not post_path.is_file():
            checks.append(GateCheck(f"blog_post_{lang}", False, f"Missing {post_path}"))
            continue
        text = post_path.read_text(encoding="utf-8")
        is_public = "draft: false" in text and "visible: false" not in text
        has_middle_dot = "·" in text

        # Editorial self-reading checks (outside fenced/inline code)
        no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        no_code = re.sub(r"`[^`\n]+`", "", no_code)
        tilde_pair_lines = [ln for ln in no_code.splitlines() if ln.count("~") >= 2]
        em_dash_count = no_code.count("—") + no_code.count(" -- ")
        heading_colons = [
            ln
            for ln in no_code.splitlines()
            if (ln.startswith("## ") or ln.startswith("### ") or ln.startswith("title:"))
            and (":" in (ln.split(":", 1)[1] if ln.startswith("title:") else ln))
        ]
        numbered_headings = [
            ln for ln in no_code.splitlines() if re.match(r"^#{2,3}\s+\d+[\.\s]", ln)
        ]
        bullet_lines = [ln for ln in no_code.splitlines() if ln.startswith("- ")]
        slop_hits = re.findall(
            r"(?i)\b(?:game-changer|delve|tapestry|paramount|pivotal|unlock the power|going beyond|not just .{1,35} but)\b|"
            r"혁신적|압도적|패러다임|단순히.{0,20}아니라|을 넘어|를 넘어|뉴럴 하이브리드|실증",
            no_code,
        )
        footnote_count = len(re.findall(r"\[\*\s", text))
        table_footnotes = sum(1 for ln in text.splitlines() if ln.startswith("|") and "[* " in ln)
        superscript_count = len(re.findall(r"\(\^[^)]+\)", no_code))
        code_block_count = len(re.findall(r"```[a-z]+:title=", text))
        figure_count = len(re.findall(r"!\[[^\]]*\]\([^)]+\)", text))
        table_count = len(re.findall(r"\{\{table-caption:", text))

        ok = (
            is_public
            and not has_middle_dot
            and not tilde_pair_lines
            and em_dash_count == 0
            and not heading_colons
            and not numbered_headings
            and len(bullet_lines) <= 12
            and not slop_hits
            and footnote_count >= 12
            and table_footnotes >= 4
            and (superscript_count >= 6 if lang == "ko" else True)
            and code_block_count >= 4
            and figure_count >= 8
            and table_count >= 6
            and 14000 <= len(text) <= 52000
        )
        checks.append(
            GateCheck(
                f"blog_post_{lang}",
                ok,
                f"len={len(text)}, public={is_public}, middle_dot={has_middle_dot}, "
                f"em_dash={em_dash_count}, heading_colons={len(heading_colons)}, num_headings={len(numbered_headings)}, "
                f"bullets={len(bullet_lines)}, slop={len(slop_hits)}, footnotes={footnote_count} (tbl={table_footnotes}), "
                f"sup={superscript_count}, code={code_block_count}, figs={figure_count}, tables={table_count}",
            )
        )

        # Also validate rendered Next.js SSG HTML if built (catches CommonMark bold/footnote/KaTeX leaks)
        html_path = blog_dir / ".next" / "server" / "app" / lang / "posts" / f"{slug}.html"
        if html_path.is_file():
            raw_html = html_path.read_text(encoding="utf-8")
            dom = re.sub(r"<script\b[^>]*>.*?</script>", "", raw_html, flags=re.DOTALL)
            dom = re.sub(r"<style\b[^>]*>.*?</style>", "", dom, flags=re.DOTALL)
            dom_no_pre = re.sub(r"<pre\b[^>]*>.*?</pre>", "", dom, flags=re.DOTALL)
            raw_bold = len(re.findall(r"\*\*", dom_no_pre))
            raw_fn = len(re.findall(r"\[\*", dom_no_pre))
            raw_sup = len(re.findall(r"\(\^", dom_no_pre))
            raw_sc = len(re.findall(r"\{\{", dom_no_pre))
            del_tags = len(re.findall(r"<del\b", dom_no_pre))
            katex_err = len(re.findall(r"katex-error", dom_no_pre, flags=re.I))
            prev_err = len(re.findall(r"Preview unavailable", dom_no_pre))
            html_ok = (raw_bold + raw_fn + raw_sup + raw_sc + del_tags + katex_err + prev_err) == 0
            checks.append(
                GateCheck(
                    f"rendered_html_{lang}",
                    html_ok,
                    f"raw_bold={raw_bold}, raw_fn={raw_fn}, raw_sup={raw_sup}, raw_sc={raw_sc}, "
                    f"del={del_tags}, katex_err={katex_err}, preview_err={prev_err}",
                )
            )

    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated quality gates for diy-verl-grpo-torchtpu")
    parser.add_argument("--stage", choices=("code", "experiment", "blog", "all"), default="code")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--blog-dir", type=Path, default=Path.home() / "blog.sungmin.me")
    args = parser.parse_args()

    checks: list[GateCheck] = []
    if args.stage in ("code", "all"):
        checks.extend(run_code_gates())
    if args.stage in ("experiment", "all"):
        checks.extend(run_experiment_gates(args.results_dir))
    if args.stage in ("blog", "all"):
        checks.extend(run_blog_gates(args.blog_dir))

    failed = 0
    for chk in checks:
        status = "PASS" if chk.passed else "FAIL"
        print(f"[{status}] {chk.name}: {chk.detail}")
        if not chk.passed:
            failed += 1

    if failed:
        print(f"\nQuality gate FAILED ({failed}/{len(checks)} checks failed).", file=sys.stderr)
        sys.exit(1)
    print(f"\nQuality gate PASSED ({len(checks)}/{len(checks)} checks passed).")


if __name__ == "__main__":
    main()
