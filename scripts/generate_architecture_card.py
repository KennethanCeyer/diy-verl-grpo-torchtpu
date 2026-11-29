"""Generate visual, minimal borderless round-square diagrams for blog.sungmin.me.

Design principles:
  - Minimal, scannable text (zero cramped sub-descriptions or overflowing raw formulas).
  - Unbroken directional arrows with labels positioned cleanly beside/above shafts.
  - Visual hardware tiles (TPU slices) & proportional weight bars with verified safe padding.
  - Exact blog.sungmin.me monotone surface hierarchy (#FFFFFF, #F6F7F9, #ECEFF3, #101216).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from generate_blog_charts import (
    BG_SURFACE,
    BG_SURFACE_ALT,
    BG_WHITE,
    INK_DARK,
    INK_MID,
    INK_MUTED,
    SERIES_LIGHT,
    SERIES_MID,
    configure_fonts,
    save_round_square,
)


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = BG_SURFACE,
    edge: str = "none",
    lw: float = 0.0,
    rounding: float = 0.032,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    muted: bool = False,
) -> None:
    """Draw a clean, unbroken directional arrow."""
    color = SERIES_MID if muted else INK_DARK
    ax.add_patch(
        patches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=7.0,head_width=4.2",
            color=color,
            linewidth=1.7 if not muted else 1.55,
            linestyle="--" if muted else "-",
            zorder=5,
        )
    )


def _draw_chip_grid(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    chip_labels: list[str],
    *,
    dark_parent: bool = False,
    footer_tag: str = "",
) -> None:
    """Draw 4 visual TPU chip tiles linked by a subtle ICI interconnect bar."""
    n = len(chip_labels)
    gap = 0.014
    tile_w = (w - gap * (n - 1)) / n
    tile_h = h * 0.60 if footer_tag else h
    tile_y = y + (h - tile_h)

    bar_y = tile_y + tile_h / 2
    ax.plot(
        [x + tile_w / 2, x + w - tile_w / 2],
        [bar_y, bar_y],
        color="#4B5563" if dark_parent else SERIES_LIGHT,
        linewidth=2.4,
        zorder=3,
    )

    for idx, lbl in enumerate(chip_labels):
        tx = x + idx * (tile_w + gap)
        tile_fill = "#1F242D" if dark_parent else BG_WHITE
        tile_edge = "#374151" if dark_parent else "#E2E6EC"
        txt_c = BG_WHITE if dark_parent else INK_DARK
        _rbox(ax, tx, tile_y, tile_w, tile_h, fill=tile_fill, edge=tile_edge, lw=1.0, rounding=0.018, zorder=4)
        ax.text(
            tx + tile_w / 2,
            tile_y + tile_h / 2,
            lbl,
            fontsize=7.6,
            fontweight="bold",
            color=txt_c,
            ha="center",
            va="center",
            zorder=5,
        )

    if footer_tag:
        ax.text(
            x + w / 2,
            y + 0.004,
            footer_tag,
            fontsize=8.0,
            fontweight="semibold",
            color="#9CA3AF" if dark_parent else INK_MUTED,
            ha="center",
            va="bottom",
            zorder=5,
        )


def plot_architecture(output: Path, lang: str) -> None:
    """Diagram 1: Minimal 2-slice TPU hardware topology + CPU reward cluster."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top dataset pill
    _rbox(ax, 0.16, 0.86, 0.68, 0.095, fill=BG_SURFACE, rounding=0.030)
    top_title = "Bilingual Writing Dataset" if lang == "en" else "이중언어 교정 학습 데이터"
    ax.text(0.50, 0.922, top_title, fontsize=10.4, fontweight="bold", color=INK_DARK, ha="center", va="center")
    ax.text(0.50, 0.884, "CoEdIT / C4_200M / W&I / KO", fontsize=8.2, color=INK_MID, ha="center", va="center")

    # Slice 1: Rollout (left) — generous horizontal gap to right card (0.45 -> 0.55)
    _rbox(ax, 0.04, 0.42, 0.41, 0.32, fill=BG_SURFACE, rounding=0.034)
    ax.text(0.245, 0.712, "TPU SLICE 1", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
    ax.text(0.245, 0.662, "vLLM-TorchTPU", fontsize=11.0, fontweight="bold", color=INK_DARK, ha="center", va="center")
    _draw_chip_grid(
        ax,
        0.072,
        0.455,
        0.346,
        0.155,
        ["TP 0", "TP 1", "TP 2", "TP 3"],
        dark_parent=False,
        footer_tag="Tensor Parallel",
    )

    # Host CPU Reward Engine (right)
    _rbox(ax, 0.55, 0.42, 0.41, 0.32, fill=BG_SURFACE_ALT, rounding=0.034)
    ax.text(0.755, 0.712, "HOST CPU", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
    ax.text(0.755, 0.662, "Reward Engine", fontsize=11.0, fontweight="bold", color=INK_DARK, ha="center", va="center")

    bars = [
        ("RoBERTa-CoLA", 0.30, INK_DARK),
        ("Multilingual-E5", 0.30, "#374151"),
        ("Edit-F0.5 + Gates", 0.40, SERIES_MID),
    ]
    for i, (lbl, frac, col) in enumerate(bars):
        by = 0.592 - i * 0.064
        ax.text(0.585, by + 0.017, lbl, fontsize=8.0, fontweight="semibold", color=INK_DARK, ha="left", va="center")
        _rbox(ax, 0.585, by - 0.013, 0.34, 0.017, fill=BG_WHITE, rounding=0.008, zorder=3)
        _rbox(ax, 0.585, by - 0.013, 0.34 * (frac / 0.45), 0.017, fill=col, rounding=0.008, zorder=4)

    # Slice 0: Trainer (bottom dark card)
    _rbox(ax, 0.06, 0.05, 0.88, 0.245, fill=INK_DARK, rounding=0.036)
    ax.text(0.50, 0.272, "TPU SLICE 0", fontsize=7.9, fontweight="bold", color="#9CA3AF", ha="center", va="top")
    ax.text(0.50, 0.228, "TorchTitan GRPO Trainer", fontsize=11.2, fontweight="bold", color=BG_WHITE, ha="center", va="center")
    _draw_chip_grid(
        ax,
        0.13,
        0.072,
        0.74,
        0.122,
        ["FSDP 0", "FSDP 1", "FSDP 2", "FSDP 3"],
        dark_parent=True,
        footer_tag="SimpleFSDP + Splash Attention",
    )

    # Clean UNBROKEN arrows with labels positioned cleanly beside/above shafts
    _arrow(ax, 0.245, 0.850, 0.245, 0.750)
    ax.text(0.270, 0.800, "Prompts", fontsize=8.4, fontweight="semibold", color=INK_MID, ha="left", va="center")

    _arrow(ax, 0.460, 0.580, 0.540, 0.580)
    ax.text(0.500, 0.614, "G = 8", fontsize=8.4, fontweight="bold", color=INK_DARK, ha="center", va="center")

    _arrow(ax, 0.755, 0.410, 0.755, 0.305)
    ax.text(0.778, 0.358, "Advantage", fontsize=8.4, fontweight="semibold", color=INK_MID, ha="left", va="center")

    _arrow(ax, 0.245, 0.305, 0.245, 0.410, muted=True)
    ax.text(0.270, 0.358, "tpu-sync (1.66s)", fontsize=8.4, fontweight="semibold", color=INK_MID, ha="left", va="center")

    save_round_square(fig, output)


def plot_reward_pipeline(output: Path, lang: str) -> None:
    """Diagram 2: Minimal proportional reward axes + dual safety gates."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top input pill
    _rbox(ax, 0.20, 0.865, 0.60, 0.085, fill=BG_SURFACE, rounding=0.028)
    in_title = "Draft Revision (<revised>)" if lang == "en" else "교정 후보 문장 (<revised>)"
    ax.text(0.50, 0.9075, in_title, fontsize=10.4, fontweight="bold", color=INK_DARK, ha="center", va="center")

    # Center proportional weight panel — clean single-line rows, generous breathing room
    _rbox(ax, 0.05, 0.415, 0.90, 0.375, fill=BG_SURFACE, rounding=0.034)
    sec_title = "4-Axis Weighted Score (1.00)" if lang == "en" else "4축 가중 보상 합산 (합계 1.00)"
    ax.text(0.10, 0.750, sec_title, fontsize=10.2, fontweight="bold", color=INK_DARK, ha="left", va="center")

    ribbon_x = 0.10
    ribbon_w = 0.80
    ribbon_y = 0.678
    ribbon_h = 0.038
    segs = [
        (0.30, INK_DARK, "30%"),
        (0.30, "#374151", "30%"),
        (0.20, SERIES_MID, "20%"),
        (0.20, SERIES_LIGHT, "20%"),
    ]
    cur_x = ribbon_x
    for frac, col, pct_lbl in segs:
        sw = ribbon_w * frac - 0.008
        _rbox(ax, cur_x, ribbon_y, sw, ribbon_h, fill=col, rounding=0.010, zorder=3)
        txt_col = BG_WHITE if col in (INK_DARK, "#374151") else INK_DARK
        ax.text(cur_x + sw / 2, ribbon_y + ribbon_h / 2, pct_lbl, fontsize=8.4, fontweight="bold", color=txt_col, ha="center", va="center", zorder=4)
        cur_x += ribbon_w * frac

    rows = (
        [
            ("0.30", "Grammar (CoLA + Lint)", INK_DARK),
            ("0.30", "Meaning & Facts (E5)", "#374151"),
            ("0.20", "Edit Precision (GLEU + F0.5)", SERIES_MID),
            ("0.20", "Style & Format", SERIES_LIGHT),
        ]
        if lang == "en"
        else [
            ("0.30", "문법 수용성 (CoLA + 규칙)", INK_DARK),
            ("0.30", "의미와 사실 보존 (E5)", "#374151"),
            ("0.20", "편집 정밀도 (GLEU + F0.5)", SERIES_MID),
            ("0.20", "문체와 출력 형식", SERIES_LIGHT),
        ]
    )
    for i, (wt, label, col) in enumerate(rows):
        ry = 0.618 - i * 0.056
        _rbox(ax, 0.10, ry - 0.019, 0.088, 0.038, fill=col, rounding=0.012, zorder=3)
        ax.text(
            0.144,
            ry,
            wt,
            fontsize=8.5,
            fontweight="bold",
            color=BG_WHITE if col in (INK_DARK, "#374151") else INK_DARK,
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(0.215, ry, label, fontsize=9.6, fontweight="semibold", color=INK_DARK, ha="left", va="center")

    # Dual Safety Gates — concise, spacious 2-line cards (zero overflowing code formulas)
    _rbox(ax, 0.05, 0.195, 0.425, 0.130, fill=BG_SURFACE_ALT, rounding=0.030)
    _rbox(ax, 0.525, 0.195, 0.425, 0.130, fill=BG_SURFACE_ALT, rounding=0.030)
    if lang == "en":
        ax.text(0.2625, 0.296, "SAFETY GATE 1", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
        ax.text(0.2625, 0.254, "Fact / Meaning Loss", fontsize=9.8, fontweight="bold", color=INK_DARK, ha="center", va="center")
        ax.text(0.2625, 0.218, "Cap score", fontsize=8.4, color=INK_MID, ha="center", va="center")

        ax.text(0.7375, 0.296, "SAFETY GATE 2", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
        ax.text(0.7375, 0.254, "Lazy Copy-Paste", fontsize=9.8, fontweight="bold", color=INK_DARK, ha="center", va="center")
        ax.text(0.7375, 0.218, "0.45x penalty", fontsize=8.4, color=INK_MID, ha="center", va="center")
        final_lbl = "GRPO Scalar Reward (0.0 - 1.0)"
    else:
        ax.text(0.2625, 0.296, "안전 장치 1", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
        ax.text(0.2625, 0.254, "사실 및 의미 훼손", fontsize=9.8, fontweight="bold", color=INK_DARK, ha="center", va="center")
        ax.text(0.2625, 0.218, "점수 상한 제한", fontsize=8.4, color=INK_MID, ha="center", va="center")

        ax.text(0.7375, 0.296, "안전 장치 2", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
        ax.text(0.7375, 0.254, "원문 그대로 복사", fontsize=9.8, fontweight="bold", color=INK_DARK, ha="center", va="center")
        ax.text(0.7375, 0.218, "0.45배 감점", fontsize=8.4, color=INK_MID, ha="center", va="center")
        final_lbl = "최종 GRPO 보상 (0.0 - 1.0)"

    # Bottom scalar reward pill
    _rbox(ax, 0.18, 0.048, 0.64, 0.082, fill=INK_DARK, rounding=0.028)
    ax.text(0.50, 0.089, final_lbl, fontsize=10.2, fontweight="bold", color=BG_WHITE, ha="center", va="center")

    # Clean vertical arrows with generous clearance from box borders
    _arrow(ax, 0.50, 0.855, 0.50, 0.800)
    _arrow(ax, 0.2625, 0.405, 0.2625, 0.335)
    _arrow(ax, 0.7375, 0.405, 0.7375, 0.335)
    _arrow(ax, 0.2625, 0.185, 0.42, 0.138)
    _arrow(ax, 0.7375, 0.185, 0.58, 0.138)

    save_round_square(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for lang in ("ko", "en"):
        configure_fonts(lang)
        plot_architecture(args.output_dir / f"disaggregated-architecture-{lang}.png", lang)
        plot_reward_pipeline(args.output_dir / f"reward-pipeline-{lang}.png", lang)
    print(f"Generated minimal verified diagrams in {args.output_dir}")


if __name__ == "__main__":
    main()
