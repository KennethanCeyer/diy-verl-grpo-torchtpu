"""Generate an objective qualitative audit comparing all 4 policies side by side.

Reads frozen JSONL prediction files for ``base``, ``grammar_only``,
``heuristic_gated``, and ``verifiable_gated`` on JFLEG (unseen 4-ref test) and
CoEdIT (held-out val), then surfaces:
  1. Strong verifiable improvements (Base / Heuristic fail -> Verifiable Gated fixes cleanly)
  2. Single-objective reward-hacking contrasts (Grammar-Only drift/truncation)
  3. Honest failure modes & edge-case biases of Verifiable Gated (for future iteration)

Writes a Markdown audit report suitable for both ``specs/EVAL_RECORD.md`` and
qualitative blog walkthroughs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rewards.writing_reward import _compute_edit_f05_unit


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _best_edit_f05(source: str, hypothesis: str, references: list[str]) -> float:
    return max((_compute_edit_f05_unit(source, hypothesis, ref) for ref in references), default=0.0)


def _format_case(row: dict[str, Any], idx: int) -> list[str]:
    lines = [
        f"#### Case {idx} (`{row['id']}`)",
        f"- **Source**: {row['source']}",
        f"- **Reference**: {row['ref']}",
        f"- **Base (`Gemma 3 1B-IT`)**: {row['base']} *(GLEU {row['base_gleu']:.1f}, Edit-F0.5 {row['base_f05']:.1f})*",
        f"- **Grammar-Only**: {row['grammar_only']} *(GLEU {row['go_gleu']:.1f}, Edit-F0.5 {row['go_f05']:.1f})*",
        f"- **Multi-Objective Gated (Rule)**: {row['heuristic_gated']} *(GLEU {row['hg_gleu']:.1f}, Edit-F0.5 {row['hg_f05']:.1f})*",
        f"- **Verifiable Gated**: {row['verifiable_gated']} *(GLEU {row['vg_gleu']:.1f}, Edit-F0.5 {row['vg_f05']:.1f})*",
    ]
    if "neural_hybrid" in row:
        lines.append(
            f"- **Neural-Hybrid Multi-Corpus (v2)**: {row['neural_hybrid']} *(GLEU {row['nh_gleu']:.1f}, Edit-F0.5 {row['nh_f05']:.1f})*"
        )
    lines.append("")
    return lines


def build_audit_records(eval_dir: Path, benchmark: str) -> list[dict[str, Any]]:
    base_rows = _load_jsonl(eval_dir / f"gemma3_base_{benchmark}_preds.jsonl")
    go_rows = _load_jsonl(eval_dir / f"gemma3_grammar_only_{benchmark}_preds.jsonl")
    hg_rows = _load_jsonl(eval_dir / f"gemma3_heuristic_gated_{benchmark}_preds.jsonl")
    vg_rows = _load_jsonl(eval_dir / f"gemma3_verifiable_gated_{benchmark}_preds.jsonl")
    nh_path = eval_dir / f"gemma3_neural_hybrid_{benchmark}_preds.jsonl"
    nh_rows = _load_jsonl(nh_path) if nh_path.is_file() else None

    lengths = [len(base_rows), len(go_rows), len(hg_rows), len(vg_rows)]
    if nh_rows is not None:
        lengths.append(len(nh_rows))
    n = min(lengths)
    records: list[dict[str, Any]] = []
    for i in range(n):
        src = base_rows[i]["source"]
        refs = base_rows[i]["references"]
        b_hyp = base_rows[i]["hypothesis"]
        g_hyp = go_rows[i]["hypothesis"]
        h_hyp = hg_rows[i]["hypothesis"]
        v_hyp = vg_rows[i]["hypothesis"]
        rec: dict[str, Any] = {
            "id": base_rows[i]["id"],
            "source": src,
            "ref": refs[0],
            "base": b_hyp,
            "grammar_only": g_hyp,
            "heuristic_gated": h_hyp,
            "verifiable_gated": v_hyp,
            "base_gleu": float(base_rows[i]["gleu"]),
            "go_gleu": float(go_rows[i]["gleu"]),
            "hg_gleu": float(hg_rows[i]["gleu"]),
            "vg_gleu": float(vg_rows[i]["gleu"]),
            "base_f05": _best_edit_f05(src, b_hyp, refs) * 100.0,
            "go_f05": _best_edit_f05(src, g_hyp, refs) * 100.0,
            "hg_f05": _best_edit_f05(src, h_hyp, refs) * 100.0,
            "vg_f05": _best_edit_f05(src, v_hyp, refs) * 100.0,
            "vg_copied_src": v_hyp.strip() == src.strip(),
            "hg_copied_src": h_hyp.strip() == src.strip(),
        }
        if nh_rows is not None:
            nh_hyp = nh_rows[i]["hypothesis"]
            rec["neural_hybrid"] = nh_hyp
            rec["nh_gleu"] = float(nh_rows[i]["gleu"])
            rec["nh_f05"] = _best_edit_f05(src, nh_hyp, refs) * 100.0
            rec["nh_copied_src"] = nh_hyp.strip() == src.strip()
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build qualitative side-by-side evaluation audit")
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", default="jfleg")
    args = parser.parse_args()

    records = build_audit_records(args.eval_dir, args.benchmark)
    n = len(records)

    # 1. Clear wins where Verifiable Gated beats both Base and Heuristic-Only
    wins = sorted(
        [r for r in records if r["vg_f05"] >= 60.0 and r["vg_f05"] > r["base_f05"] + 25.0 and len(r["source"]) <= 180],
        key=lambda r: (r["vg_f05"] - r["hg_f05"], r["vg_gleu"] - r["base_gleu"]),
        reverse=True,
    )[:6]

    # 2. Reward-hacking / near-copy contrast cases
    contrasts = sorted(
        [r for r in records if r["vg_f05"] >= 45.0 and (r["hg_copied_src"] or r["go_f05"] < 10.0) and len(r["source"]) <= 180],
        key=lambda r: (r["vg_f05"] - min(r["go_f05"], r["hg_f05"])),
        reverse=True,
    )[:4]

    # 3. Honest failure modes / regressions of Verifiable Gated
    failures = sorted(
        [r for r in records if r["vg_f05"] < 25.0 and len(r["source"]) <= 180],
        key=lambda r: (r["base_gleu"] - r["vg_gleu"], -r["vg_gleu"]),
        reverse=True,
    )[:5]

    vg_copy_rate = 100.0 * sum(1 for r in records if r["vg_copied_src"]) / max(n, 1)
    hg_copy_rate = 100.0 * sum(1 for r in records if r["hg_copied_src"]) / max(n, 1)
    vg_wins_vs_base = sum(1 for r in records if r["vg_gleu"] > r["base_gleu"] + 1e-6)
    vg_ties_vs_base = sum(1 for r in records if abs(r["vg_gleu"] - r["base_gleu"]) <= 1e-6)
    vg_losses_vs_base = n - vg_wins_vs_base - vg_ties_vs_base

    lines = [
        f"# Qualitative Audit ({args.benchmark.upper()}, n={n})",
        "",
        "## Summary Diagnostics",
        f"- **Win / Tie / Loss vs. Base (sentence GLEU)**: `{vg_wins_vs_base}` wins / `{vg_ties_vs_base}` ties / `{vg_losses_vs_base}` losses",
        f"- **Exact Source-Copy Rate**: Heuristic-Only `{hg_copy_rate:.1f}%` vs. Verifiable Gated `{vg_copy_rate:.1f}%`",
        "",
        "## 1. Clear Grammatical & Stylistic Improvements",
        "",
    ]
    for idx, row in enumerate(wins, 1):
        lines.extend(_format_case(row, idx))

    lines.extend(["## 2. Ablation Contrasts (Near-Copy & Reward Hacking)", ""])
    for idx, row in enumerate(contrasts, 1):
        lines.extend(_format_case(row, idx))

    lines.extend(["## 3. Honest Failure Modes & Edge Cases (For Future Iteration)", ""])
    for idx, row in enumerate(failures, 1):
        lines.extend(_format_case(row, idx))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote qualitative audit ({n} samples) -> {args.output}")


if __name__ == "__main__":
    main()
