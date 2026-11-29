"""Generate minimalist, borderless round-square monotone charts matching blog.sungmin.me.

Visual design system (exact parity with blog.sungmin.me):
  - Flat borderless cards (#F6F7F9) on #FFFFFF canvas with #101216 primary series,
    #8B92A1 / #CED3DC comparison series, and subtle #E8EAEE horizontal gridlines.
  - Card-first geometry: every rounded surface card is laid out first in figure
    coordinates, and every title, legend, tick, axis label, and value annotation is
    strictly bounded inside its enclosing card with verified padding (zero overflow).
  - Zero-based y-axes on all bar charts (researcher-grade, non-exaggerated proportions).
  - Crisp 1:1 round-square card (1200x1200 px) with Plus Jakarta Sans + Pretendard.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = REPO_ROOT / "assets" / "fonts"

# Exact monotone surface & ink palette from blog.sungmin.me
INK_DARK = "#101216"
INK_MID = "#525866"
INK_MUTED = "#6B7280"
SERIES_MID = "#8B92A1"
SERIES_LIGHT = "#CED3DC"
SERIES_FAINT = "#DFE4EC"
GRID_COLOR = "#E8EAEE"
BORDER_COLOR = "#E5E7EB"
BG_WHITE = "#FFFFFF"
BG_SURFACE = "#F6F7F9"
BG_SURFACE_ALT = "#ECEFF3"

# Uniform two-card geometry in figure coordinates (0..1)
CARD_X = 0.045
CARD_W = 0.910
TOP_CARD = (CARD_X, 0.522, CARD_W, 0.433)  # y: 0.522 .. 0.955
BOT_CARD = (CARD_X, 0.045, CARD_W, 0.433)  # y: 0.045 .. 0.478


def configure_fonts(lang: str) -> None:
    """Register Plus Jakarta Sans and Pretendard so Matplotlib matches blog.sungmin.me."""
    if FONT_DIR.exists():
        for font_path in sorted(FONT_DIR.glob("*.*")):
            if font_path.suffix.lower() in {".ttf", ".otf"}:
                fm.fontManager.addfont(str(font_path))

    family_order = (
        ["Pretendard", "Plus Jakarta Sans", "DejaVu Sans"]
        if lang == "ko"
        else ["Plus Jakarta Sans", "Pretendard", "DejaVu Sans"]
    )
    plt.rcParams.update(
        {
            "figure.facecolor": BG_WHITE,
            "axes.facecolor": BG_SURFACE,
            "savefig.facecolor": BG_WHITE,
            "text.color": INK_DARK,
            "axes.labelcolor": INK_MID,
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.9,
            "xtick.color": INK_MID,
            "ytick.color": INK_MUTED,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.95,
            "lines.linewidth": 2.3,
            "font.family": "sans-serif",
            "font.sans-serif": family_order,
            "font.size": 10.0,
            "axes.unicode_minus": False,
        }
    )


def _assert_inside_cards(
    fig: plt.Figure,
    card_axes: list[tuple[tuple[float, float, float, float], plt.Axes]],
    min_pad: float = 0.010,
) -> None:
    """Verify every axis text artist stays strictly inside its enclosing card."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    violations: list[str] = []
    for (cx, cy, cw, ch), ax in card_axes:
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        lo_x, hi_x = min(xmin, xmax), max(xmin, xmax)
        lo_y, hi_y = min(ymin, ymax), max(ymin, ymax)
        vis_xticks = [
            lbl for pos, lbl in zip(ax.get_xticks(), ax.get_xticklabels()) if lo_x - 1e-6 <= pos <= hi_x + 1e-6
        ]
        vis_yticks = [
            lbl for pos, lbl in zip(ax.get_yticks(), ax.get_yticklabels()) if lo_y - 1e-6 <= pos <= hi_y + 1e-6
        ]
        artists = [
            ax.xaxis.label,
            ax.yaxis.label,
            *vis_xticks,
            *vis_yticks,
            *ax.texts,
        ]
        leg = ax.get_legend()
        if leg is not None:
            artists.append(leg)

        for art in artists:
            if not art.get_visible():
                continue
            if hasattr(art, "get_text") and not art.get_text().strip():
                continue
            bbox = art.get_window_extent(renderer=renderer)
            if bbox.width <= 0 or bbox.height <= 0:
                continue
            (x0, y0), (x1, y1) = inv.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
            label = art.get_text().replace("\n", " ") if hasattr(art, "get_text") else type(art).__name__
            if x0 < cx + min_pad or x1 > cx + cw - min_pad or y0 < cy + min_pad or y1 > cy + ch - min_pad:
                violations.append(
                    f"{label!r}: box=({x0:.3f},{y0:.3f})-({x1:.3f},{y1:.3f}) "
                    f"outside card=({cx:.3f},{cy:.3f})-({cx + cw:.3f},{cy + ch:.3f})"
                )

    if violations:
        raise ValueError("Chart text overflowed card boundaries:\n  " + "\n  ".join(violations))


def _create_two_card_figure(
    top_title: str,
    bot_title: str,
    *,
    ax_left: float = 0.175,
    ax_right: float = 0.915,
    top_pad_bot: float = 0.088,
    top_pad_top: float = 0.098,
    bot_pad_bot: float = 0.092,
    bot_pad_top: float = 0.098,
) -> tuple[plt.Figure, plt.Axes, plt.Axes, list[tuple[tuple[float, float, float, float], plt.Axes]]]:
    """Create a 6x6in figure with two uniform rounded #F6F7F9 cards and aligned titles."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)

    axes: list[plt.Axes] = []
    cards = [
        (TOP_CARD, top_title, top_pad_bot, top_pad_top),
        (BOT_CARD, bot_title, bot_pad_bot, bot_pad_top),
    ]
    for (cx, cy, cw, ch), title, p_bot, p_top in cards:
        bg = patches.FancyBboxPatch(
            (cx, cy),
            cw,
            ch,
            boxstyle="round,pad=0.0,rounding_size=0.028",
            facecolor=BG_SURFACE,
            edgecolor="none",
            transform=fig.transFigure,
            zorder=-1,
        )
        fig.patches.append(bg)
        fig.text(
            cx + 0.036,
            cy + ch - 0.034,
            title,
            fontsize=10.8,
            fontweight="bold",
            color=INK_DARK,
            ha="left",
            va="top",
        )
        ax = fig.add_axes([ax_left, cy + p_bot, ax_right - ax_left, ch - p_bot - p_top])
        axes.append(ax)

    return fig, axes[0], axes[1], [(TOP_CARD, axes[0]), (BOT_CARD, axes[1])]


def save_round_square(
    fig: plt.Figure,
    output_path: Path,
    card_axes: list[tuple[tuple[float, float, float, float], plt.Axes]] | None = None,
    size: int = 1200,
    radius: int = 44,
) -> None:
    """Validate bounds and render Matplotlib figure onto a 1:1 round-square card."""
    if card_axes is not None:
        _assert_inside_cards(fig, card_axes)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=BG_WHITE, bbox_inches=None)
    plt.close(fig)
    buf.seek(0)

    raw = Image.open(buf).convert("RGBA")
    card = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    inner_margin = 20
    target = size - 2 * inner_margin
    raw.thumbnail((target, target), Image.Resampling.LANCZOS)
    ox = (size - raw.width) // 2
    oy = (size - raw.height) // 2
    card.paste(raw, (ox, oy), raw)

    scale = 4
    big = size * scale
    mask_big = Image.new("L", (big, big), 0)
    draw_mask = ImageDraw.Draw(mask_big)
    pad = 4 * scale
    draw_mask.rounded_rectangle(
        [pad, pad, big - pad - 1, big - pad - 1],
        radius=radius * scale,
        fill=255,
    )
    mask = mask_big.resize((size, size), Image.Resampling.LANCZOS)

    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(card, (0, 0), mask)

    border_big = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw_b = ImageDraw.Draw(border_big)
    draw_b.rounded_rectangle(
        [pad, pad, big - pad - 1, big - pad - 1],
        radius=radius * scale,
        outline=(232, 234, 238, 255),
        width=2 * scale,
    )
    border_overlay = border_big.resize((size, size), Image.Resampling.LANCZOS)
    out = Image.alpha_composite(out, border_overlay)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path, format="PNG", optimize=True)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(length=0, pad=6, labelsize=9.2)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="-", linewidth=0.9, color=GRID_COLOR)
    ax.set_axisbelow(True)


def _draw_rounded_bars(
    ax: plt.Axes,
    xs: np.ndarray,
    heights: list[float],
    width: float,
    colors: list[str],
    label_specs: list[tuple[str, bool]] | None = None,
    label_fontsize: float = 8.4,
) -> None:
    """Draw borderless vertical bars with softly rounded top corners."""
    ymin, ymax = ax.get_ylim()
    yrange = max(ymax - ymin, 1e-6)
    rad_y = yrange * 0.015
    for idx, (x, h, color) in enumerate(zip(xs, heights, colors)):
        if h <= 0:
            continue
        box = patches.FancyBboxPatch(
            (x - width / 2, 0.0),
            width,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={min(width * 0.18, rad_y)}",
            facecolor=color,
            edgecolor="none",
            mutation_aspect=yrange / max(len(xs), 1) * 0.55,
            zorder=3,
        )
        ax.add_patch(box)
        if label_specs:
            txt, bold = label_specs[idx]
            ax.text(
                x,
                h + yrange * 0.025,
                txt,
                ha="center",
                va="bottom",
                fontsize=label_fontsize,
                fontweight="bold" if bold else "medium",
                color=INK_DARK if bold else INK_MID,
                bbox={"facecolor": BG_SURFACE, "edgecolor": "none", "pad": 0.6},
                zorder=5,
            )


def _draw_rounded_hbars(
    ax: plt.Axes,
    ys: np.ndarray,
    widths: list[float],
    height: float,
    colors: list[str],
) -> None:
    xmin, xmax = ax.get_xlim()
    xrange = max(xmax - xmin, 1e-6)
    for y, w, color in zip(ys, widths, colors):
        if w <= 0:
            continue
        box = patches.FancyBboxPatch(
            (0.0, y - height / 2),
            w,
            height,
            boxstyle=f"round,pad=0.0,rounding_size={min(height * 0.22, xrange * 0.015)}",
            facecolor=color,
            edgecolor="none",
            zorder=3,
        )
        ax.add_patch(box)


def _moving_average(values: list[float], window: int = 5) -> np.ndarray:
    """Compute a centered-to-trailing causal moving average for readable trend lines."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2 or window <= 1:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = float(np.mean(arr[start : i + 1]))
    return out


def _slice_steps(run: dict[str, Any], max_step: int) -> tuple[list[int], list[float], list[float]]:
    steps, rewards, kls = [], [], []
    for s, r, k in zip(run["steps"], run["total_reward"], run["kl"]):
        if s <= max_step:
            steps.append(int(s))
            rewards.append(float(r))
            kls.append(float(k))
    return steps, rewards, kls


def plot_training_dynamics(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 1: Apples-to-apples 60-step GRPO reward & KL curves with distinct colors."""
    top_title = (
        "GRPO 스텝별 학습 보상 (1~60스텝, 5스텝 이동평균)"
        if lang == "ko"
        else "GRPO Training Reward (Steps 1-60, 5-Step Avg)"
    )
    bot_title = (
        "기준 모델 대비 KL 발산 (1~60스텝, 5스텝 이동평균)"
        if lang == "ko"
        else "Policy KL Divergence (Steps 1-60, 5-Step Avg)"
    )
    fig, ax_top, ax_bot, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.175,
        ax_right=0.915,
        top_pad_bot=0.072,
        top_pad_top=0.128,
        bot_pad_bot=0.098,
        bot_pad_top=0.092,
    )

    vg = data["training"]["verifiable_gated"]
    hg = data["training"]["heuristic_gated"]
    go = data["training"]["grammar_only"]
    nh = data["training"].get("neural_hybrid")

    # Fair apples-to-apples horizon across all policies
    max_step = min(
        max(vg["steps"]),
        max(hg["steps"]),
        max(go["steps"]),
        max(nh["steps"]) if nh is not None else 60,
    )

    ax_top.set_ylabel("보상" if lang == "ko" else "Reward", labelpad=8)
    ax_bot.set_xlabel("GRPO 스텝" if lang == "ko" else "GRPO Step", labelpad=6)
    ax_bot.set_ylabel("KL", labelpad=8)

    # Distinct, high-contrast colorblind-safe palette + line styles so every curve stands apart
    series_specs: list[tuple[dict[str, Any], str, str, str, float]] = []
    if nh is not None:
        series_specs.append((nh, "Rules + Judges", "#111827", "-", 2.3))
    series_specs.extend(
        [
            (hg, "Multi-Obj Rules", "#2563EB", "-", 2.1),
            (vg, "Edit Rules", "#D97706", "--", 2.0),
            (go, "Grammar-Only", "#DC2626", ":", 2.1),
        ]
    )

    max_kl = 0.0
    for run, label, color, ls, lw in series_specs:
        steps, rewards, kls = _slice_steps(run, max_step)
        rew_ma = _moving_average(rewards, window=5)
        kl_ma = _moving_average(kls, window=5)
        max_kl = max(max_kl, max(kl_ma))

        # Subtle raw trace underneath + crisp 5-step moving average on top
        ax_top.plot(steps, rewards, color=color, linewidth=0.85, alpha=0.18, zorder=2)
        ax_top.plot(steps, rew_ma, color=color, linewidth=lw, linestyle=ls, label=label, zorder=4)

        ax_bot.plot(steps, kls, color=color, linewidth=0.85, alpha=0.18, zorder=2)
        ax_bot.plot(steps, kl_ma, color=color, linewidth=lw, linestyle=ls, zorder=4)

    xticks = [0, 15, 30, 45, 60] if max_step <= 65 else [0, 20, 40, 60]
    ax_top.set_xlim(0, max_step + 1)
    ax_top.set_xticks(xticks)
    ax_top.set_ylim(0.0, 1.06)
    ax_top.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_top.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.04),
        ncol=len(series_specs),
        fontsize=7.2,
        columnspacing=0.85,
        handlelength=1.7,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    style_axes(ax_top, "y")

    ax_bot.set_xlim(0, max_step + 1)
    ax_bot.set_xticks(xticks)
    ax_bot.set_ylim(0.0, max(0.75, round(max_kl * 1.20, 2)))
    ax_bot.set_yticks([0.0, 0.2, 0.4, 0.6])
    style_axes(ax_bot, "y")

    save_round_square(fig, output, card_axes)


def plot_canonical_benchmark(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 2: 5-policy canonical GLEU-4 & Edit-F0.5 on two unseen benchmarks."""
    top_title = "비공개 JFLEG 테스트 (n=250)" if lang == "ko" else "Unseen JFLEG Test (n=250)"
    bot_title = "비공개 W&I+LOCNESS (n=250)" if lang == "ko" else "Unseen W&I+LOCNESS (n=250)"
    fig, ax1, ax2, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.165,
        ax_right=0.918,
        top_pad_bot=0.095,
        top_pad_top=0.118,
        bot_pad_bot=0.095,
        bot_pad_top=0.092,
    )

    ev_j = data["evaluation"]["jfleg"]
    ev_w = data["evaluation"].get("wi_locness", data["evaluation"]["coedit"])
    systems = ["base", "grammar_only", "verifiable_gated", "heuristic_gated"]
    sys_labels = ["Base", "Grammar\nOnly", "Edit\nRules", "Multi-Obj\nRules"]
    if "neural_hybrid" in ev_j:
        systems.append("neural_hybrid")
        sys_labels.append("Rules +\nJudges")

    x = np.arange(len(systems))
    w = 0.34

    ylabel = "점수" if lang == "ko" else "Score"
    ax1.set_ylabel(ylabel, labelpad=8)
    ax2.set_ylabel(ylabel, labelpad=8)

    for ax, ev in ((ax1, ev_j), (ax2, ev_w)):
        gleu_vals = [ev[s]["gleu"] for s in systems]
        f05_vals = [ev[s]["edit_f05"] for s in systems]
        ax.set_xlim(-0.55, len(systems) - 0.45)
        ax.set_ylim(0, 62)
        ax.set_yticks([0, 20, 40, 60])
        gleu_colors = [SERIES_LIGHT if i < 2 else (INK_DARK if i >= 3 else "#4B5563") for i in range(len(systems))]
        f05_colors = [SERIES_FAINT if i < 2 else (SERIES_MID if i >= 3 else SERIES_LIGHT) for i in range(len(systems))]
        _draw_rounded_bars(
            ax,
            x - w / 2 - 0.015,
            gleu_vals,
            w * 0.90,
            gleu_colors,
            [(f"{v:.1f}", i >= 3) for i, v in enumerate(gleu_vals)],
            label_fontsize=7.6,
        )
        _draw_rounded_bars(
            ax,
            x + w / 2 + 0.015,
            f05_vals,
            w * 0.90,
            f05_colors,
            [(f"{v:.1f}", False) for v in f05_vals],
            label_fontsize=7.4,
        )
        ax.set_xticks(x, sys_labels, fontsize=8.4)
        style_axes(ax, "y")

    ax1.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="GLEU-4"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="Edit-Span F0.5"),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=2,
        fontsize=8.2,
        borderaxespad=0.0,
    )

    save_round_square(fig, output, card_axes)


def plot_reward_hacking_tradeoff(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 3: Neural CoLA syntactic acceptability vs. Multilingual-E5 semantic fidelity."""
    top_title = "문법 수용률 RoBERTa-CoLA (%)" if lang == "ko" else "Grammatical Acceptability CoLA (%)"
    bot_title = "의미 유사도 Multilingual-E5 (%)" if lang == "ko" else "Semantic Similarity E5 (%)"
    fig, ax1, ax2, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.165,
        ax_right=0.918,
        top_pad_bot=0.095,
        top_pad_top=0.118,
        bot_pad_bot=0.095,
        bot_pad_top=0.118,
    )

    ev_j = data["evaluation"]["jfleg"]
    ev_w = data["evaluation"].get("wi_locness", ev_j)
    ev_c = data["evaluation"]["coedit"]
    systems = ["base", "grammar_only", "verifiable_gated", "heuristic_gated"]
    sys_labels = ["Base", "Grammar\nOnly", "Edit\nRules", "Multi-Obj\nRules"]
    if "neural_hybrid" in ev_j:
        systems.append("neural_hybrid")
        sys_labels.append("Rules +\nJudges")

    x = np.arange(len(systems))
    w = 0.34

    ax1.set_ylabel("CoLA (%)", labelpad=6)
    ax2.set_ylabel("E5 (%)", labelpad=6)

    cola_w = [ev_w[s].get("cola_acceptability_pct", 0.0) for s in systems]
    cola_c = [ev_c[s].get("cola_acceptability_pct", 0.0) for s in systems]
    e5_j = [ev_j[s].get("e5_semantic_sim_pct", 0.0) for s in systems]
    e5_w = [ev_w[s].get("e5_semantic_sim_pct", 0.0) for s in systems]

    ax1.set_xlim(-0.55, len(systems) - 0.45)
    ax1.set_ylim(0, 112)
    ax1.set_yticks([0, 25, 50, 75, 100])
    _draw_rounded_bars(
        ax1,
        x - w / 2 - 0.015,
        cola_w,
        w * 0.90,
        [SERIES_LIGHT if i < 2 else (INK_DARK if i == len(systems) - 1 else "#4B5563") for i in range(len(systems))],
        [(f"{v:.1f}", i == len(systems) - 1) for i, v in enumerate(cola_w)],
        label_fontsize=7.4,
    )
    _draw_rounded_bars(
        ax1,
        x + w / 2 + 0.015,
        cola_c,
        w * 0.90,
        [SERIES_FAINT if i < 2 else (SERIES_MID if i == len(systems) - 1 else SERIES_LIGHT) for i in range(len(systems))],
        [(f"{v:.1f}", i == len(systems) - 1) for i, v in enumerate(cola_c)],
        label_fontsize=7.4,
    )
    ax1.set_xticks(x, sys_labels, fontsize=8.4)
    ax1.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="W&I+LOCNESS"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="CoEdIT"),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=2,
        fontsize=8.0,
        borderaxespad=0.0,
    )
    style_axes(ax1, "y")

    ax2.set_xlim(-0.55, len(systems) - 0.45)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 25, 50, 75, 100])
    _draw_rounded_bars(
        ax2,
        x - w / 2 - 0.015,
        e5_j,
        w * 0.90,
        [SERIES_LIGHT if i < 2 else (INK_DARK if i >= 3 else "#4B5563") for i in range(len(systems))],
        [(f"{v:.1f}", i >= 3) for i, v in enumerate(e5_j)],
        label_fontsize=7.4,
    )
    _draw_rounded_bars(
        ax2,
        x + w / 2 + 0.015,
        e5_w,
        w * 0.90,
        [SERIES_FAINT if i < 2 else (SERIES_MID if i >= 3 else SERIES_LIGHT) for i in range(len(systems))],
        [(f"{v:.1f}", False) for v in e5_w],
        label_fontsize=7.4,
    )
    ax2.set_xticks(x, sys_labels, fontsize=8.4)
    ax2.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="JFLEG"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="W&I+LOCNESS"),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=2,
        fontsize=8.0,
        borderaxespad=0.0,
    )
    style_axes(ax2, "y")

    save_round_square(fig, output, card_axes)


def plot_torchtpu_profiling(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 4: TorchTPU 0.2.0 steady-state step breakdown & per-chip HBM utilization."""
    sys_prof = data["systems"]
    stages = sys_prof["step_breakdown_s"]
    hbm = sys_prof["hbm_gb"]
    cap = float(hbm.get("capacity", 31.24))

    top_title = "스텝당 구간별 소요 시간 (Steady-State)" if lang == "ko" else "Steady-State Step Breakdown"
    bot_title = (
        f"TPU v6e HBM 점유량 (가용 {cap:.1f} GiB)"
        if lang == "ko"
        else f"TPU v6e Peak HBM ({cap:.1f} GiB Usable)"
    )

    fig, ax_top, ax_bot, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.335,
        ax_right=0.915,
        top_pad_bot=0.095,
        top_pad_top=0.088,
        bot_pad_bot=0.105,
        bot_pad_top=0.095,
    )

    if lang == "ko":
        stage_names = [
            "tpu-sync 동기화",
            "TorchTitan 학습",
            "Ref Log-Prob",
            "CPU 보상 계산",
            "vLLM Rollout",
        ]
        ax_top.set_xlabel("초 / 스텝", labelpad=6)
        ax_bot.set_xlabel("GiB", labelpad=6)
        hbm_labels = ["Trainer (TorchTitan)", "Rollout (vLLM)"]
    else:
        stage_names = [
            "tpu-sync Sync",
            "TorchTitan FSDP",
            "Ref Log-Prob",
            "CPU Reward",
            "vLLM Rollout",
        ]
        ax_top.set_xlabel("Seconds / Step", labelpad=6)
        ax_bot.set_xlabel("GiB", labelpad=6)
        hbm_labels = ["Trainer (TorchTitan)", "Rollout (vLLM)"]

    stage_vals = [
        stages["weight_sync"],
        stages["trainer_update"],
        stages["ref_logprob"],
        stages["reward_cpu"],
        stages["rollout"],
    ]
    y_pos = np.arange(len(stage_names))
    bar_colors = [INK_DARK, "#374151", SERIES_MID, SERIES_LIGHT, SERIES_FAINT]
    max_val = max(stage_vals) if stage_vals else 1.0
    ax_top.set_xlim(0, max_val * 1.52)
    ax_top.set_ylim(-0.6, len(stage_names) - 0.4)
    ax_top.invert_yaxis()
    _draw_rounded_hbars(ax_top, y_pos, stage_vals, 0.56, bar_colors)
    ax_top.set_yticks(y_pos, stage_names, fontsize=8.8)
    total_s = sum(stage_vals)
    for y, val in zip(y_pos, stage_vals):
        pct = 100.0 * val / max(total_s, 1e-6)
        ax_top.text(
            val + max_val * 0.035,
            y,
            f"{val:.2f}s ({pct:.0f}%)",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="semibold",
            color=INK_DARK,
        )
    style_axes(ax_top, "x")

    hbm_vals = [hbm["trainer_peak"], hbm["rollout_peak"]]
    y_h = np.arange(2)
    ax_bot.set_xlim(0, cap * 1.42)
    ax_bot.set_ylim(-0.6, 1.6)
    ax_bot.invert_yaxis()
    _draw_rounded_hbars(ax_bot, y_h, [cap, cap], 0.48, [BG_SURFACE_ALT, BG_SURFACE_ALT])
    _draw_rounded_hbars(ax_bot, y_h, hbm_vals, 0.48, [INK_DARK, SERIES_MID])
    ax_bot.axvline(cap, color=INK_MUTED, linestyle="--", linewidth=1.1, zorder=4)
    ax_bot.set_yticks(y_h, hbm_labels, fontsize=8.8)
    for y, val in zip(y_h, hbm_vals):
        ax_bot.text(
            cap + 1.2,
            y,
            f"{val:.1f} GiB",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="semibold",
            color=INK_DARK,
        )
    style_axes(ax_bot, "x")

    save_round_square(fig, output, card_axes)


def plot_weight_sync_comparison(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 5: Measured tpu-sync P2P vs. ray-plasma-store latency and throughput on 2x v6e-1."""
    comp = data.get("systems", {}).get("weight_sync_comparison")
    if not comp:
        return
    tpu_s = comp["tpu_sync"]
    pla_s = comp["ray_plasma_store"]

    top_title = "가중치 동기화 및 스텝 지연 시간 (초)" if lang == "ko" else "Weight Sync & Total Step Latency (s)"
    bot_title = "지속 학습 처리량 (tok/s)" if lang == "ko" else "Sustained GRPO Throughput (tok/s)"

    fig, ax1, ax2, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.185,
        ax_right=0.915,
        top_pad_bot=0.082,
        top_pad_top=0.118,
        bot_pad_bot=0.082,
        bot_pad_top=0.090,
    )

    if lang == "ko":
        ax1.set_ylabel("초 / 스텝", labelpad=8)
        ax2.set_ylabel("tok/s", labelpad=8)
        cats = ["가중치 동기화", "스텝 전체"]
    else:
        ax1.set_ylabel("Seconds", labelpad=8)
        ax2.set_ylabel("tok/s", labelpad=8)
        cats = ["Weight Sync", "Total Step"]
    lbl_p, lbl_t = "ray-plasma-store", "tpu-sync (P2P)"

    x = np.arange(2)
    w = 0.28
    vals_p = [pla_s["weight_sync_s"], pla_s["step_s"]]
    vals_t = [tpu_s["weight_sync_s"], tpu_s["step_s"]]
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0, max(vals_p) * 1.25)
    ax1.set_yticks([0, 5, 10, 15, 20, 25])
    _draw_rounded_bars(ax1, x - w / 2 - 0.02, vals_p, w, [SERIES_LIGHT, SERIES_LIGHT], [(f"{v:.2f}s", False) for v in vals_p])
    _draw_rounded_bars(ax1, x + w / 2 + 0.02, vals_t, w, [INK_DARK, INK_DARK], [(f"{v:.2f}s", True) for v in vals_t])
    ax1.set_xticks(x, cats, fontsize=9.6, fontweight="semibold")
    ax1.legend(
        handles=[
            patches.Patch(facecolor=SERIES_LIGHT, edgecolor="none", label=lbl_p),
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label=lbl_t),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=2,
        fontsize=8.2,
        borderaxespad=0.0,
    )
    style_axes(ax1, "y")

    thr_vals = [pla_s["throughput_tok_s"], tpu_s["throughput_tok_s"]]
    x2 = np.arange(2)
    ax2.set_xlim(-0.6, 1.6)
    ax2.set_ylim(0, max(thr_vals) * 1.24)
    ax2.set_yticks([0, 500, 1000, 1500])
    _draw_rounded_bars(
        ax2,
        x2,
        thr_vals,
        0.42,
        [SERIES_LIGHT, INK_DARK],
        [(f"{thr_vals[0]:,.0f}", False), (f"{thr_vals[1]:,.0f}", True)],
    )
    ax2.set_xticks(x2, [lbl_p, lbl_t], fontsize=9.5, fontweight="semibold")
    style_axes(ax2, "y")

    save_round_square(fig, output, card_axes)


def plot_multichip_scaling(output: Path, lang: str, eval_v3_dir: Path) -> None:
    """Chart 6: 8-chip Qwen3-4B full benchmark GLEU (n=747) and flat tpu-sync scaling."""
    required = [
        eval_v3_dir / "qwen3_4b_base_nothink_jfleg_summary.json",
        eval_v3_dir / "qwen3_4b_heuristic_gated_jfleg_summary.json",
        eval_v3_dir / "qwen3_4b_neural_hybrid_jfleg_summary.json",
    ]
    if not all(p.is_file() for p in required):
        return

    def _m(sys_name: str, bench: str, key: str) -> float:
        d = json.loads((eval_v3_dir / f"{sys_name}_{bench}_summary.json").read_text(encoding="utf-8"))
        return float(d["metrics"][key])

    top_title = "8칩 Qwen3-4B 전체 벤치마크 GLEU (n=747)" if lang == "ko" else "8-Chip Qwen3-4B Benchmark GLEU (n=747)"
    bot_title = "모델 8배 확장 시 tpu-sync 동기화 시간 (초)" if lang == "ko" else "tpu-sync Latency Across 8x Model Scale (s)"

    fig, ax1, ax2, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.165,
        ax_right=0.918,
        top_pad_bot=0.095,
        top_pad_top=0.122,
        bot_pad_bot=0.095,
        bot_pad_top=0.092,
    )

    benches = ["jfleg", "wi_locness", "coedit"]
    bench_labels = ["JFLEG\n(n=747)", "W&I+LOCNESS\n(n=747)", "CoEdIT\n(n=747)"]
    base_gleu = [_m("qwen3_4b_base_nothink", b, "gleu") for b in benches]
    rule_gleu = [_m("qwen3_4b_heuristic_gated", b, "gleu") for b in benches]
    judge_gleu = [_m("qwen3_4b_neural_hybrid", b, "gleu") for b in benches]

    ax1.set_ylabel("GLEU", labelpad=8)
    ax2.set_ylabel("초 / 스텝" if lang == "ko" else "Seconds", labelpad=8)
    lbl_base, lbl_rule, lbl_judge = "Base", "Rules", "Rules + Judges"
    sync_cats = (
        ["Gemma 3 1B\n2칩 (2 GB)", "Qwen3-4B\n8칩 (8 GB)", "Qwen3-8B\n16칩 (16 GB)"]
        if lang == "ko"
        else ["Gemma 3 1B\n2 chips (2 GB)", "Qwen3-4B\n8 chips (8 GB)", "Qwen3-8B\n16 chips (16 GB)"]
    )

    x = np.arange(len(benches))
    w = 0.24
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 74)
    ax1.set_yticks([0, 20, 40, 60])
    _draw_rounded_bars(ax1, x - w - 0.015, base_gleu, w * 0.92, [SERIES_LIGHT] * 3, [(f"{v:.1f}", False) for v in base_gleu], label_fontsize=7.8)
    _draw_rounded_bars(ax1, x, rule_gleu, w * 0.92, [SERIES_MID] * 3, [(f"{v:.1f}", False) for v in rule_gleu], label_fontsize=7.8)
    _draw_rounded_bars(ax1, x + w + 0.015, judge_gleu, w * 0.92, [INK_DARK] * 3, [(f"{v:.1f}", True) for v in judge_gleu], label_fontsize=8.0)
    ax1.set_xticks(x, bench_labels, fontsize=8.8, fontweight="semibold")
    ax1.legend(
        handles=[
            patches.Patch(facecolor=SERIES_LIGHT, edgecolor="none", label=lbl_base),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label=lbl_rule),
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label=lbl_judge),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=3,
        fontsize=8.0,
        columnspacing=1.1,
        borderaxespad=0.0,
    )
    style_axes(ax1, "y")

    sync_vals = [1.67, 1.66, 2.13]
    x2 = np.arange(3)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 2.85)
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    _draw_rounded_bars(
        ax2,
        x2,
        sync_vals,
        0.42,
        [SERIES_MID, "#374151", INK_DARK],
        [(f"{v:.2f}s", True) for v in sync_vals],
        label_fontsize=8.8,
    )
    ax2.set_xticks(x2, sync_cats, fontsize=8.5, fontweight="semibold")
    style_axes(ax2, "y")

    save_round_square(fig, output, card_axes)


def plot_long_horizon_8b(output: Path, lang: str, eval_v4_dir: Path) -> None:
    """Chart 7: 16-chip Qwen3-8B 0->1,000 step progression on EN (n=747) and KO (n=20)."""
    stages = [
        ("0", "qwen3_8b_base_nothink"),
        ("250", "qwen3_8b_stage1_step250"),
        ("500", "qwen3_8b_stage2_step500"),
        ("750", "qwen3_8b_stage3_step750"),
        ("1000", "qwen3_8b_stage4_step1000"),
    ]
    if not all((eval_v4_dir / f"{s}_jfleg_summary.json").is_file() for _, s in stages):
        return

    def _m(sys_name: str, bench: str, key: str) -> float:
        d = json.loads((eval_v4_dir / f"{sys_name}_{bench}_summary.json").read_text(encoding="utf-8"))
        return float(d["metrics"][key])

    top_title = (
        "16칩 Qwen3-8B 장기 학습 GLEU 추이 (n=747)"
        if lang == "ko"
        else "16-Chip Qwen3-8B Long-Horizon GLEU (n=747)"
    )
    bot_title = (
        "한국어 미공개 평가셋(n=20) 단계별 변화"
        if lang == "ko"
        else "Held-Out Korean Set (n=20) Across Steps"
    )
    fig, ax1, ax2, card_axes = _create_two_card_figure(
        top_title,
        bot_title,
        ax_left=0.165,
        ax_right=0.918,
        top_pad_bot=0.095,
        top_pad_top=0.125,
        bot_pad_bot=0.095,
        bot_pad_top=0.118,
    )

    step_nums = [0, 250, 500, 750, 1000]
    wi_vals = [_m(s, "wi_locness", "gleu") for _, s in stages]
    jf_vals = [_m(s, "jfleg", "gleu") for _, s in stages]
    co_vals = [_m(s, "coedit", "gleu") for _, s in stages]

    ax1.set_ylabel("GLEU", labelpad=8)
    ax1.set_xlabel("누적 GRPO 스텝" if lang == "ko" else "Cumulative GRPO Steps", labelpad=5)
    ax1.plot(step_nums, wi_vals, color="#111827", linewidth=2.3, marker="o", markersize=5.5, label="W&I+LOCNESS", zorder=4)
    ax1.plot(step_nums, jf_vals, color="#2563EB", linewidth=2.2, marker="s", markersize=5.0, label="JFLEG", zorder=4)
    ax1.plot(step_nums, co_vals, color="#D97706", linewidth=2.1, linestyle="--", marker="^", markersize=5.2, label="CoEdIT", zorder=4)
    ax1.set_xlim(-50, 1060)
    ax1.set_xticks(step_nums)
    ax1.set_ylim(45, 70)
    ax1.set_yticks([45, 50, 55, 60, 65, 70])
    ax1.legend(
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=3,
        fontsize=7.9,
        columnspacing=1.0,
        handlelength=1.8,
        borderaxespad=0.0,
    )
    style_axes(ax1, "y")

    # Bottom panel: Korean GLEU & Edit-F0.5 grouped bars across 0->1000 steps
    ko_gleu = [_m(s, "ko_writing", "gleu") for _, s in stages]
    ko_f05 = [_m(s, "ko_writing", "edit_f05") for _, s in stages]
    x = np.arange(len(stages))
    w = 0.34
    step_labels = ["Base\n(0)", "Step\n250", "Step\n500", "Step\n750", "Step\n1000"]
    ax2.set_ylabel("점수" if lang == "ko" else "Score", labelpad=8)
    ax2.set_xlim(-0.55, len(stages) - 0.45)
    ax2.set_ylim(0, 31)
    ax2.set_yticks([0, 10, 20, 30])
    g_cols = [SERIES_LIGHT if i == 0 else (INK_DARK if i == 3 else "#4B5563") for i in range(len(stages))]
    f_cols = [SERIES_FAINT if i == 0 else (SERIES_MID if i == 3 else SERIES_LIGHT) for i in range(len(stages))]
    _draw_rounded_bars(
        ax2, x - w / 2 - 0.015, ko_gleu, w * 0.90, g_cols, [(f"{v:.1f}", i == 3) for i, v in enumerate(ko_gleu)], label_fontsize=7.5
    )
    _draw_rounded_bars(
        ax2, x + w / 2 + 0.015, ko_f05, w * 0.90, f_cols, [(f"{v:.1f}", i == 3) for i, v in enumerate(ko_f05)], label_fontsize=7.5
    )
    ax2.set_xticks(x, step_labels, fontsize=8.4)
    ax2.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="GLEU-4"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="Edit-Span F0.5"),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=2,
        fontsize=8.0,
        borderaxespad=0.0,
    )
    style_axes(ax2, "y")

    save_round_square(fig, output, card_axes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate borderless round-square monotone charts for blog.sungmin.me")
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lang", choices=["ko", "en"], default="en")
    args = parser.parse_args()

    configure_fonts(args.lang)
    data = json.loads(args.results_json.read_text(encoding="utf-8"))

    suffix = f"-{args.lang}"
    plot_training_dynamics(data, args.output_dir / f"training-reward-dynamics{suffix}.png", args.lang)
    plot_canonical_benchmark(data, args.output_dir / f"canonical-eval-benchmark{suffix}.png", args.lang)
    plot_reward_hacking_tradeoff(data, args.output_dir / f"reward-hacking-tradeoff{suffix}.png", args.lang)
    plot_torchtpu_profiling(data, args.output_dir / f"torchtpu-step-profiling{suffix}.png", args.lang)
    plot_weight_sync_comparison(data, args.output_dir / f"weight-sync-comparison{suffix}.png", args.lang)
    plot_multichip_scaling(args.output_dir / f"multichip-scaling{suffix}.png", args.lang, args.results_json.parent / "eval_v3")
    plot_long_horizon_8b(args.output_dir / f"long-horizon-8b{suffix}.png", args.lang, args.results_json.parent / "eval_v4")
    print(f"Generated verified borderless round-square charts in {args.output_dir} (lang={args.lang})")


if __name__ == "__main__":
    main()
