"""Generate visual, borderless round-square monotone hardware & pipeline diagrams for blog.sungmin.me.

Design principles:
  - Visual-first layout (hardware chip tiles for 4-chip SimpleFSDP & TP=4, proportional weight bars
    for reward axes, compact filter gates) instead of text-heavy flowchart boxes.
  - Clean English technical terms inside diagrams (avoiding awkward Hangul transliterations).
  - Exact blog.sungmin.me flat surface hierarchy (#FFFFFF, #F6F7F9, #ECEFF3, #101216, #8B92A1, #CED3DC).
  - Crisp 1:1 round-square card (1200x1200 px) with Plus Jakarta Sans / Pretendard typography.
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
    label: str = "",
    *,
    lx: float | None = None,
    ly: float | None = None,
    muted: bool = False,
) -> None:
    color = SERIES_MID if muted else INK_DARK
    ax.add_patch(
        patches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color=color,
            linewidth=1.55 if not muted else 1.4,
            linestyle="--" if muted else "-",
            zorder=5,
        )
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            fontsize=8.3,
            fontweight="semibold",
            color="#374151",
            ha="center",
            va="center",
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.28,rounding_size=0.22",
                "facecolor": BG_WHITE,
                "edgecolor": "none",
            },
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
    """Draw 4 visual TPU v6e chip tiles connected by an ICI interconnect bar."""
    n = len(chip_labels)
    gap = 0.014
    tile_w = (w - gap * (n - 1)) / n
    tile_h = h * 0.62 if footer_tag else h
    tile_y = y + (h - tile_h)

    # Interconnect horizontal bar behind chips
    bar_y = tile_y + tile_h / 2
    ax.plot(
        [x + tile_w / 2, x + w - tile_w / 2],
        [bar_y, bar_y],
        color="#4B5563" if dark_parent else SERIES_LIGHT,
        linewidth=2.6,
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
            y + 0.008,
            footer_tag,
            fontsize=8.0,
            fontweight="semibold",
            color="#9CA3AF" if dark_parent else INK_MUTED,
            ha="center",
            va="bottom",
            zorder=5,
        )


def plot_architecture(output: Path, lang: str) -> None:
    """Diagram 1: Visual 2-slice TPU v6e-4 hardware topology + CPU reward cluster."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top dataset pill
    _rbox(ax, 0.14, 0.855, 0.72, 0.10, fill=BG_SURFACE, rounding=0.032)
    top_title = "Bilingual Writing Curriculum" if lang == "en" else "이중언어 학습 코퍼스"
    ax.text(0.50, 0.922, top_title, fontsize=10.6, fontweight="bold", color=INK_DARK, ha="center", va="center")
    ax.text(0.50, 0.882, "CoEdIT  |  C4_200M  |  W&I+LOCNESS  |  KO", fontsize=8.3, color=INK_MID, ha="center", va="center")

    # Slice 1: Rollout v6e-4 (left)
    _rbox(ax, 0.03, 0.405, 0.45, 0.34, fill=BG_SURFACE, rounding=0.036)
    ax.text(0.255, 0.718, "TPU SLICE 1 (v6e-4)", fontsize=8.0, fontweight="bold", color=INK_MUTED, ha="center", va="top")
    ax.text(0.255, 0.672, "vLLM-TorchTPU", fontsize=11.4, fontweight="bold", color=INK_DARK, ha="center", va="center")
    ax.text(0.255, 0.625, "Pallas Paged Attention", fontsize=8.5, color=INK_MID, ha="center", va="center")
    _draw_chip_grid(ax, 0.065, 0.435, 0.38, 0.145, ["TP 0", "TP 1", "TP 2", "TP 3"], dark_parent=False, footer_tag="4-Chip Tensor Parallel (G = 8)")

    # Host CPU Reward Worker (right)
    _rbox(ax, 0.54, 0.405, 0.43, 0.34, fill=BG_SURFACE_ALT, rounding=0.036)
    ax.text(0.755, 0.718, "HOST CPU WORKERS", fontsize=8.0, fontweight="bold", color=INK_MUTED, ha="center", va="top")
    ax.text(0.755, 0.672, "Neural-Hybrid Reward", fontsize=11.0, fontweight="bold", color=INK_DARK, ha="center", va="center")

    # 3 visual mini-bars inside CPU Reward card
    bars = [("RoBERTa-CoLA", 0.30, INK_DARK), ("Multilingual-E5", 0.30, "#374151"), ("Edit-F0.5 + Gate", 0.40, SERIES_MID)]
    for i, (lbl, frac, col) in enumerate(bars):
        by = 0.595 - i * 0.065
        ax.text(0.575, by + 0.018, lbl, fontsize=8.0, fontweight="semibold", color=INK_DARK, ha="left", va="center")
        _rbox(ax, 0.575, by - 0.014, 0.36, 0.018, fill=BG_WHITE, rounding=0.008, zorder=3)
        _rbox(ax, 0.575, by - 0.014, 0.36 * (frac / 0.45), 0.018, fill=col, rounding=0.008, zorder=4)

    # Slice 0: Trainer v6e-4 (bottom dark card)
    _rbox(ax, 0.06, 0.045, 0.88, 0.255, fill=INK_DARK, rounding=0.038)
    ax.text(0.50, 0.278, "TPU SLICE 0 (v6e-4)", fontsize=8.1, fontweight="bold", color="#9CA3AF", ha="center", va="top")
    ax.text(0.50, 0.233, "TorchTitan GRPO Trainer", fontsize=11.6, fontweight="bold", color=BG_WHITE, ha="center", va="center")
    _draw_chip_grid(
        ax,
        0.13,
        0.070,
        0.74,
        0.125,
        ["FSDP 0", "FSDP 1", "FSDP 2", "FSDP 3"],
        dark_parent=True,
        footer_tag="SimpleFSDP (DP = 4)  |  Splash Attention  |  torch.compile",
    )

    # Clean directional arrows with English technical labels
    _arrow(ax, 0.255, 0.850, 0.255, 0.752, "Prompts", lx=0.255, ly=0.801)
    _arrow(ax, 0.485, 0.575, 0.535, 0.575, "G = 8", ly=0.618)
    _arrow(ax, 0.755, 0.400, 0.755, 0.306, "GRPO Advantage", lx=0.755, ly=0.353)
    _arrow(ax, 0.255, 0.306, 0.255, 0.400, "tpu-sync P2P (1.66s)", lx=0.255, ly=0.353, muted=True)

    save_round_square(fig, output)


def plot_reward_pipeline(output: Path, lang: str) -> None:
    """Diagram 2: Visual proportional weight bars + dual anti-hacking safety gates."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top input pill
    _rbox(ax, 0.16, 0.865, 0.68, 0.095, fill=BG_SURFACE, rounding=0.03)
    in_title = "Rollout Candidate" if lang == "en" else "생성된 교정 후보 문장"
    ax.text(0.50, 0.928, in_title, fontsize=10.6, fontweight="bold", color=INK_DARK, ha="center", va="center")
    ax.text(0.50, 0.888, "<think>...</think>  +  <revised>...</revised>", fontsize=8.4, color=INK_MID, ha="center", va="center")

    # Center proportional bar panel
    _rbox(ax, 0.04, 0.385, 0.92, 0.415, fill=BG_SURFACE, rounding=0.036)
    sec_title = "4-Axis Weighted Score (Sum = 1.00)" if lang == "en" else "4축 가중 보상 합산 (합계 1.00)"
    ax.text(0.085, 0.768, sec_title, fontsize=10.0, fontweight="bold", color=INK_DARK, ha="left", va="center")

    # Stacked proportion ribbon across top of panel
    ribbon_x = 0.085
    ribbon_w = 0.83
    ribbon_y = 0.695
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
        ax.text(cur_x + sw / 2, ribbon_y + ribbon_h / 2, pct_lbl, fontsize=8.2, fontweight="bold", color=txt_col, ha="center", va="center", zorder=4)
        cur_x += ribbon_w * frac

    # 4 clean horizontal bar rows with metric breakdown
    rows = [
        ("0.30", "RoBERTa-CoLA + Lint", "Syntactic acceptability & gain" if lang == "en" else "문법 수용성 및 원문 대비 개선", INK_DARK),
        ("0.30", "Multilingual-E5 + Literals", "Semantic cosine + numbers/code/URLs" if lang == "en" else "의미 유사도 및 숫자/코드/URL 보존", "#374151"),
        ("0.20", "GLEU-4 + Edit-Span F0.5", "Surgical edit anchoring" if lang == "en" else "과잉 수정을 막는 편집 정밀도", SERIES_MID),
        ("0.20", "Anti-Slop + <revised>", "No filler, no duplicates, clean tag" if lang == "en" else "상투어/중복 감점 및 태그 준수", SERIES_LIGHT),
    ]
    for i, (wt, name, desc, col) in enumerate(rows):
        ry = 0.618 - i * 0.068
        _rbox(ax, 0.085, ry - 0.022, 0.085, 0.046, fill=col, rounding=0.014, zorder=3)
        ax.text(0.1275, ry + 0.001, wt, fontsize=8.4, fontweight="bold", color=BG_WHITE if col in (INK_DARK, "#374151") else INK_DARK, ha="center", va="center", zorder=4)
        ax.text(0.195, ry + 0.009, name, fontsize=9.4, fontweight="bold", color=INK_DARK, ha="left", va="center")
        ax.text(0.195, ry - 0.014, desc, fontsize=8.0, color=INK_MID, ha="left", va="center")

    # Dual Safety Gates (2 side-by-side gate cards)
    _rbox(ax, 0.04, 0.190, 0.44, 0.130, fill=BG_SURFACE_ALT, rounding=0.03)
    ax.text(0.26, 0.292, "SAFETY GATE 1", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
    ax.text(0.26, 0.252, "Semantic / Fact Collapse", fontsize=9.4, fontweight="bold", color=INK_DARK, ha="center", va="center")
    ax.text(0.26, 0.214, "Literal < 0.25 or E5 < 0.30 -> Cap", fontsize=7.9, color=INK_MID, ha="center", va="center")

    _rbox(ax, 0.52, 0.190, 0.44, 0.130, fill=BG_SURFACE_ALT, rounding=0.03)
    ax.text(0.74, 0.292, "SAFETY GATE 2", fontsize=7.8, fontweight="bold", color=INK_MUTED, ha="center", va="top")
    ax.text(0.74, 0.252, "Lazy Source Copy", fontsize=9.4, fontweight="bold", color=INK_DARK, ha="center", va="center")
    ax.text(0.74, 0.214, "Copy Sim > 0.97 & F0.5 < 0.10 -> x0.45", fontsize=7.9, color=INK_MID, ha="center", va="center")

    # Bottom scalar reward pill
    _rbox(ax, 0.18, 0.045, 0.64, 0.088, fill=INK_DARK, rounding=0.03)
    ax.text(0.50, 0.089, "GRPO Scalar Reward [0.0 - 1.0]", fontsize=10.4, fontweight="bold", color=BG_WHITE, ha="center", va="center")

    _arrow(ax, 0.50, 0.860, 0.50, 0.806)
    _arrow(ax, 0.26, 0.380, 0.26, 0.326)
    _arrow(ax, 0.74, 0.380, 0.74, 0.326)
    _arrow(ax, 0.26, 0.185, 0.42, 0.138)
    _arrow(ax, 0.74, 0.185, 0.58, 0.138)

    save_round_square(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for lang in ("ko", "en"):
        configure_fonts(lang)
        plot_architecture(args.output_dir / f"disaggregated-architecture-{lang}.png", lang)
        plot_reward_pipeline(args.output_dir / f"reward-pipeline-{lang}.png", lang)
    print(f"Generated visual hardware & reward diagrams in {args.output_dir}")


if __name__ == "__main__":
    main()
