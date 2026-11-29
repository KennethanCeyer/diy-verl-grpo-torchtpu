"""Generate minimalist, borderless round-square monotone charts matching blog.sungmin.me.

Visual design system (exact parity with blog.sungmin.me):
  - Flat borderless panels (#F6F7F9) on #FFFFFF canvas with #101216 primary series,
    #8B92A1 / #CED3DC comparison series, and subtle #E8EAEE horizontal gridlines.
  - Zero-based y-axes on all bar charts (researcher-grade, non-exaggerated proportions).
  - Rounded bar corners, exact blog typography (Plus Jakarta Sans + Pretendard).
  - Crisp 1:1 round-square card (1200x1200 px), zero slide headers/footers, zero middle dots.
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
            "font.size": 10.5,
            "axes.unicode_minus": False,
        }
    )


def save_round_square(fig: plt.Figure, output_path: Path, size: int = 1200, radius: int = 44) -> None:
    """Render Matplotlib figure onto a 1:1 round-square card with subtle anti-aliased edge."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=BG_WHITE, bbox_inches=None)
    plt.close(fig)
    buf.seek(0)

    raw = Image.open(buf).convert("RGBA")
    card = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    inner_margin = 24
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


def _add_surface_backdrop(fig: plt.Figure, ax: plt.Axes, pad_x: float = 0.085, pad_y_top: float = 0.065, pad_y_bot: float = 0.065) -> None:
    """Place a borderless rounded #F6F7F9 surface behind an axes panel."""
    pos = ax.get_position()
    bg = patches.FancyBboxPatch(
        (pos.x0 - pad_x, pos.y0 - pad_y_bot),
        pos.width + pad_x + 0.03,
        pos.height + pad_y_top + pad_y_bot,
        boxstyle="round,pad=0.0,rounding_size=0.03",
        facecolor=BG_SURFACE,
        edgecolor="none",
        transform=fig.transFigure,
        zorder=-1,
    )
    fig.patches.append(bg)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(length=0, pad=6)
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
    label_fontsize: float = 8.6,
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
                h + yrange * 0.024,
                txt,
                ha="center",
                va="bottom",
                fontsize=label_fontsize,
                fontweight="bold" if bold else "medium",
                color=INK_DARK if bold else INK_MID,
                zorder=4,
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


def plot_training_dynamics(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 1: GRPO training reward & KL divergence trajectories across all runs."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    gs = fig.add_gridspec(2, 1, left=0.16, right=0.92, top=0.89, bottom=0.11, hspace=0.42)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])
    _add_surface_backdrop(fig, ax_top, pad_x=0.11, pad_y_top=0.065, pad_y_bot=0.055)
    _add_surface_backdrop(fig, ax_bot, pad_x=0.11, pad_y_top=0.065, pad_y_bot=0.075)

    vg = data["training"]["verifiable_gated"]
    hg = data["training"]["heuristic_gated"]
    go = data["training"]["grammar_only"]
    nh = data["training"].get("neural_hybrid")

    if lang == "ko":
        ax_top.set_title("GRPO 스텝별 학습 보상 (Mean Reward)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_top.set_ylabel("평균 보상")
        ax_bot.set_title("정책 KL Divergence (vs. Reference)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_bot.set_xlabel("GRPO 스텝")
        ax_bot.set_ylabel("KL")
    else:
        ax_top.set_title("GRPO Training Reward", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_top.set_ylabel("Mean Reward")
        ax_bot.set_title("Policy KL Divergence (vs. Reference)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_bot.set_xlabel("GRPO Step")
        ax_bot.set_ylabel("KL")

    if nh is not None:
        ax_top.plot(nh["steps"], nh["total_reward"], color=INK_DARK, linewidth=2.4, label="Rules + Judges (100 steps)")
        ax_top.plot(hg["steps"], hg["total_reward"], color="#4B5563", linewidth=1.9, linestyle="-", label="Multi-Obj Gated (60 steps)")
        ax_top.plot(vg["steps"], vg["total_reward"], color=SERIES_MID, linewidth=1.8, linestyle="--", label="Verifiable Gated (60 steps)")
        ax_top.plot(go["steps"], go["total_reward"], color=SERIES_LIGHT, linewidth=1.7, linestyle="-", label="Grammar-Only (60 steps)")
    else:
        ax_top.plot(hg["steps"], hg["total_reward"], color=INK_DARK, linewidth=2.4, label="Multi-Obj Gated")
        ax_top.plot(vg["steps"], vg["total_reward"], color=SERIES_MID, linewidth=2.0, linestyle="--", label="Verifiable Gated")
        ax_top.plot(go["steps"], go["total_reward"], color=SERIES_LIGHT, linewidth=1.8, linestyle="-", label="Grammar-Only")
    ax_top.set_ylim(0.0, 1.08)
    ax_top.legend(frameon=False, loc="lower right", ncol=2 if nh else 1, fontsize=7.6)
    style_axes(ax_top, "y")

    if nh is not None:
        ax_bot.plot(nh["steps"], nh["kl"], color=INK_DARK, linewidth=2.2, label="Rules + Judges")
        ax_bot.plot(hg["steps"], hg["kl"], color="#4B5563", linewidth=1.8, linestyle="-", label="Multi-Obj Gated")
        ax_bot.plot(vg["steps"], vg["kl"], color=SERIES_MID, linewidth=1.8, linestyle="--", label="Verifiable Gated")
        ax_bot.plot(go["steps"], go["kl"], color=SERIES_LIGHT, linewidth=1.7, linestyle="-", label="Grammar-Only")
    else:
        ax_bot.plot(hg["steps"], hg["kl"], color=INK_DARK, linewidth=2.2, label="Multi-Obj Gated")
        ax_bot.plot(vg["steps"], vg["kl"], color=SERIES_MID, linewidth=1.9, linestyle="--", label="Verifiable Gated")
        ax_bot.plot(go["steps"], go["kl"], color=SERIES_LIGHT, linewidth=1.8, linestyle="-", label="Grammar-Only")
    ax_bot.set_ylim(bottom=0.0)
    ax_bot.legend(frameon=False, loc="upper left", ncol=2 if nh else 1, fontsize=7.6)
    style_axes(ax_bot, "y")

    save_round_square(fig, output)


def plot_canonical_benchmark(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 2: 5-policy canonical GLEU-4 & Edit-F0.5 on two completely unseen benchmarks."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    gs = fig.add_gridspec(2, 1, left=0.14, right=0.93, top=0.89, bottom=0.11, hspace=0.46)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    _add_surface_backdrop(fig, ax1, pad_x=0.095, pad_y_top=0.065, pad_y_bot=0.055)
    _add_surface_backdrop(fig, ax2, pad_x=0.095, pad_y_top=0.065, pad_y_bot=0.075)

    ev_j = data["evaluation"]["jfleg"]
    ev_w = data["evaluation"].get("wi_locness", data["evaluation"]["coedit"])
    systems = ["base", "grammar_only", "verifiable_gated", "heuristic_gated"]
    sys_labels = ["Base", "Grammar\nOnly", "Verifiable\nGated", "Multi-Obj\n(Rule)"]
    if "neural_hybrid" in ev_j:
        systems.append("neural_hybrid")
        sys_labels.append("Rules +\nJudges")

    x = np.arange(len(systems))
    w = 0.34

    if lang == "ko":
        ax1.set_title("비공개 JFLEG 테스트 (4-Ref, n=250)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("점수 (0 - 100)")
        ax2.set_title("비공개 BEA-2019 W&I+LOCNESS (n=250)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax2.set_ylabel("점수 (0 - 100)")
    else:
        ax1.set_title("Unseen JFLEG Test (4-Ref, n=250)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("Score (0 - 100)")
        ax2.set_title("Unseen BEA-2019 W&I+LOCNESS (n=250)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax2.set_ylabel("Score (0 - 100)")

    for ax, ev in ((ax1, ev_j), (ax2, ev_w)):
        gleu_vals = [ev[s]["gleu"] for s in systems]
        f05_vals = [ev[s]["edit_f05"] for s in systems]
        ax.set_xlim(-0.55, len(systems) - 0.45)
        ax.set_ylim(0, 68)
        gleu_colors = [SERIES_LIGHT if i < 2 else (INK_DARK if i >= 3 else "#4B5563") for i in range(len(systems))]
        f05_colors = [SERIES_FAINT if i < 2 else (SERIES_MID if i >= 3 else SERIES_LIGHT) for i in range(len(systems))]
        _draw_rounded_bars(
            ax, x - w / 2 - 0.015, gleu_vals, w * 0.90, gleu_colors,
            [(f"{v:.1f}", i >= 3) for i, v in enumerate(gleu_vals)], label_fontsize=7.6,
        )
        _draw_rounded_bars(
            ax, x + w / 2 + 0.015, f05_vals, w * 0.90, f05_colors,
            [(f"{v:.1f}", False) for v in f05_vals], label_fontsize=7.4,
        )
        ax.set_xticks(x, sys_labels, fontsize=8.8)
        style_axes(ax, "y")

    ax1.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="GLEU-4"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="Edit-Span F0.5"),
        ],
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=8.4,
    )

    save_round_square(fig, output)


def plot_reward_hacking_tradeoff(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 3: Neural CoLA syntactic acceptability vs. Multilingual-E5 semantic fidelity."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    gs = fig.add_gridspec(2, 1, left=0.14, right=0.93, top=0.89, bottom=0.11, hspace=0.46)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    _add_surface_backdrop(fig, ax1, pad_x=0.095, pad_y_top=0.065, pad_y_bot=0.055)
    _add_surface_backdrop(fig, ax2, pad_x=0.095, pad_y_top=0.065, pad_y_bot=0.075)

    ev_j = data["evaluation"]["jfleg"]
    ev_w = data["evaluation"].get("wi_locness", ev_j)
    ev_c = data["evaluation"]["coedit"]
    systems = ["base", "grammar_only", "verifiable_gated", "heuristic_gated"]
    sys_labels = ["Base", "Grammar\nOnly", "Verifiable\nGated", "Multi-Obj\n(Rule)"]
    if "neural_hybrid" in ev_j:
        systems.append("neural_hybrid")
        sys_labels.append("Rules +\nJudges")

    x = np.arange(len(systems))
    w = 0.34

    if lang == "ko":
        ax1.set_title("문법 수용률 RoBERTa-CoLA (%)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("수용률 (%)")
        ax2.set_title("의미 유사도 Multilingual-E5 (%)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax2.set_ylabel("의미 유사도 (%)")
    else:
        ax1.set_title("Grammatical Acceptability RoBERTa-CoLA (%)", loc="left", fontsize=11.2, fontweight="bold", pad=12)
        ax1.set_ylabel("CoLA (%)")
        ax2.set_title("Semantic Similarity Multilingual-E5 (%)", loc="left", fontsize=11.2, fontweight="bold", pad=12)
        ax2.set_ylabel("E5 Sim (%)")

    cola_w = [ev_w[s].get("cola_acceptability_pct", 0.0) for s in systems]
    cola_c = [ev_c[s].get("cola_acceptability_pct", 0.0) for s in systems]
    e5_j = [ev_j[s].get("e5_semantic_sim_pct", 0.0) for s in systems]
    e5_w = [ev_w[s].get("e5_semantic_sim_pct", 0.0) for s in systems]

    ax1.set_xlim(-0.55, len(systems) - 0.45)
    ax1.set_ylim(0, 124)
    ax1.set_yticks([0, 25, 50, 75, 100])
    _draw_rounded_bars(
        ax1, x - w / 2 - 0.015, cola_w, w * 0.90,
        [SERIES_LIGHT if i < 2 else (INK_DARK if i == len(systems) - 1 else "#4B5563") for i in range(len(systems))],
        [(f"{v:.1f}", i == len(systems) - 1) for i, v in enumerate(cola_w)], label_fontsize=7.4,
    )
    _draw_rounded_bars(
        ax1, x + w / 2 + 0.015, cola_c, w * 0.90,
        [SERIES_FAINT if i < 2 else (SERIES_MID if i == len(systems) - 1 else SERIES_LIGHT) for i in range(len(systems))],
        [(f"{v:.1f}", i == len(systems) - 1) for i, v in enumerate(cola_c)], label_fontsize=7.4,
    )
    ax1.set_xticks(x, sys_labels, fontsize=8.8)
    ax1.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="W&I+LOCNESS"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="CoEdIT"),
        ],
        frameon=False,
        loc="upper right",
        ncol=2,
        fontsize=8.2,
    )
    style_axes(ax1, "y")

    ax2.set_xlim(-0.55, len(systems) - 0.45)
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 25, 50, 75, 100])
    _draw_rounded_bars(
        ax2, x - w / 2 - 0.015, e5_j, w * 0.90,
        [SERIES_LIGHT if i < 2 else (INK_DARK if i >= 3 else "#4B5563") for i in range(len(systems))],
        [(f"{v:.1f}", i >= 3) for i, v in enumerate(e5_j)], label_fontsize=7.4,
    )
    _draw_rounded_bars(
        ax2, x + w / 2 + 0.015, e5_w, w * 0.90,
        [SERIES_FAINT if i < 2 else (SERIES_MID if i >= 3 else SERIES_LIGHT) for i in range(len(systems))],
        [(f"{v:.1f}", False) for v in e5_w], label_fontsize=7.4,
    )
    ax2.set_xticks(x, sys_labels, fontsize=8.8)
    ax2.legend(
        handles=[
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label="JFLEG"),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label="W&I+LOCNESS"),
        ],
        frameon=False,
        loc="upper right",
        ncol=2,
        fontsize=8.2,
    )
    style_axes(ax2, "y")

    save_round_square(fig, output)


def plot_torchtpu_profiling(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 4: TorchTPU 0.2.0 steady-state step breakdown & per-chip HBM utilization."""
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    gs = fig.add_gridspec(2, 1, left=0.30, right=0.91, top=0.89, bottom=0.12, hspace=0.52, height_ratios=[1.25, 0.85])
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])
    _add_surface_backdrop(fig, ax_top, pad_x=0.25, pad_y_top=0.065, pad_y_bot=0.075)
    _add_surface_backdrop(fig, ax_bot, pad_x=0.25, pad_y_top=0.065, pad_y_bot=0.085)

    sys_prof = data["systems"]
    stages = sys_prof["step_breakdown_s"]
    hbm = sys_prof["hbm_gb"]
    cap = float(hbm.get("capacity", 31.24))

    if lang == "ko":
        stage_names = [
            "tpu-sync 가중치 동기화",
            "TorchTitan FSDP 학습",
            "Ref 정책 Log-Prob",
            "CPU 보상 및 어드밴티지",
            "vLLM Rollout (오버랩)",
        ]
        ax_top.set_title("스텝당 지연 시간 (Steady-State)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_top.set_xlabel("초 / 스텝")
        ax_bot.set_title(f"TPU v6e HBM 점유량 (가용 {cap:.1f} GiB)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_bot.set_xlabel("GiB")
        hbm_labels = ["Trainer (TorchTitan)", "Rollout (vLLM)"]
    else:
        stage_names = [
            "tpu-sync Weight Sync",
            "TorchTitan FSDP Step",
            "Ref Policy Log-Prob",
            "CPU Reward & Adv",
            "vLLM Rollout (Overlap)",
        ]
        ax_top.set_title("Steady-State Step Breakdown", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_top.set_xlabel("Seconds / Step")
        ax_bot.set_title(f"TPU v6e Peak HBM ({cap:.1f} GiB Usable)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax_bot.set_xlabel("GiB")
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
    ax_top.set_xlim(0, max_val * 1.42)
    ax_top.set_ylim(-0.6, len(stage_names) - 0.4)
    ax_top.invert_yaxis()
    _draw_rounded_hbars(ax_top, y_pos, stage_vals, 0.56, bar_colors)
    ax_top.set_yticks(y_pos, stage_names, fontsize=9.0)
    total_s = sum(stage_vals)
    for y, val in zip(y_pos, stage_vals):
        pct = 100.0 * val / max(total_s, 1e-6)
        ax_top.text(
            val + max_val * 0.03,
            y,
            f"{val:.2f}s ({pct:.0f}%)",
            va="center",
            fontsize=8.6,
            fontweight="semibold",
            color=INK_DARK,
        )
    style_axes(ax_top, "x")

    hbm_vals = [hbm["trainer_peak"], hbm["rollout_peak"]]
    y_h = np.arange(2)
    ax_bot.set_xlim(0, cap * 1.32)
    ax_bot.set_ylim(-0.6, 1.6)
    ax_bot.invert_yaxis()
    _draw_rounded_hbars(ax_bot, y_h, [cap, cap], 0.50, [BG_SURFACE_ALT, BG_SURFACE_ALT])
    _draw_rounded_hbars(ax_bot, y_h, hbm_vals, 0.50, [INK_DARK, SERIES_MID])
    ax_bot.axvline(cap, color=INK_MUTED, linestyle="--", linewidth=1.1, zorder=4)
    ax_bot.set_yticks(y_h, hbm_labels, fontsize=9.0)
    for y, val in zip(y_h, hbm_vals):
        ax_bot.text(
            cap + 1.0,
            y,
            f"{val:.1f} GiB",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="semibold",
            color=INK_DARK,
        )
    style_axes(ax_bot, "x")

    save_round_square(fig, output)


def plot_weight_sync_comparison(data: dict[str, Any], output: Path, lang: str) -> None:
    """Chart 5: Measured tpu-sync P2P vs. ray-plasma-store latency and throughput on 2x v6e-1."""
    comp = data.get("systems", {}).get("weight_sync_comparison")
    if not comp:
        return
    tpu_s = comp["tpu_sync"]
    pla_s = comp["ray_plasma_store"]

    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    gs = fig.add_gridspec(2, 1, left=0.16, right=0.92, top=0.89, bottom=0.11, hspace=0.46)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    _add_surface_backdrop(fig, ax1, pad_x=0.11, pad_y_top=0.065, pad_y_bot=0.055)
    _add_surface_backdrop(fig, ax2, pad_x=0.11, pad_y_top=0.065, pad_y_bot=0.075)

    if lang == "ko":
        ax1.set_title("스텝당 가중치 동기화 및 전체 지연 시간 (초)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("초 / 스텝 (낮을수록 우수)")
        ax2.set_title("지속 학습 처리량 비교 (tok/s)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax2.set_ylabel("tok/s (높을수록 우수)")
        cats = ["가중치 동기화", "스텝 전체"]
        lbl_p, lbl_t = "ray-plasma-store", "tpu-sync (P2P)"
    else:
        ax1.set_title("Per-Step Weight Sync & Total Step Latency (s)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("Seconds / Step (Lower is Better)")
        ax2.set_title("Sustained GRPO Throughput (tok/s)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax2.set_ylabel("tok/s (Higher is Better)")
        cats = ["Weight Sync", "Total Step"]
        lbl_p, lbl_t = "ray-plasma-store", "tpu-sync (P2P)"

    x = np.arange(2)
    w = 0.28
    vals_p = [pla_s["weight_sync_s"], pla_s["step_s"]]
    vals_t = [tpu_s["weight_sync_s"], tpu_s["step_s"]]
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0, max(vals_p) * 1.42)
    _draw_rounded_bars(ax1, x - w / 2 - 0.02, vals_p, w, [SERIES_LIGHT, SERIES_LIGHT], [(f"{v:.2f}s", False) for v in vals_p])
    _draw_rounded_bars(ax1, x + w / 2 + 0.02, vals_t, w, [INK_DARK, INK_DARK], [(f"{v:.2f}s", True) for v in vals_t])
    ax1.set_xticks(x, cats, fontsize=10.0, fontweight="semibold")
    ax1.legend(
        handles=[
            patches.Patch(facecolor=SERIES_LIGHT, edgecolor="none", label=lbl_p),
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label=lbl_t),
        ],
        frameon=False,
        loc="upper right",
        ncol=2,
        fontsize=8.6,
    )
    style_axes(ax1, "y")

    thr_vals = [pla_s["throughput_tok_s"], tpu_s["throughput_tok_s"]]
    x2 = np.arange(2)
    ax2.set_xlim(-0.6, 1.6)
    ax2.set_ylim(0, max(thr_vals) * 1.25)
    _draw_rounded_bars(
        ax2,
        x2,
        thr_vals,
        0.44,
        [SERIES_LIGHT, INK_DARK],
        [(f"{thr_vals[0]:,.0f}", False), (f"{thr_vals[1]:,.0f}", True)],
    )
    ax2.set_xticks(x2, [lbl_p, lbl_t], fontsize=9.8, fontweight="semibold")
    style_axes(ax2, "y")

    save_round_square(fig, output)


def plot_multichip_scaling(output: Path, lang: str, eval_v3_dir: Path) -> None:
    """Plot 8-chip Qwen3-4B benchmark scores (n=747) and flat tpu-sync scaling (2 vs 8 chips)."""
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

    fig = plt.figure(figsize=(7.6, 7.6))
    gs = fig.add_gridspec(2, 1, left=0.14, right=0.93, top=0.89, bottom=0.11, hspace=0.48)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    _add_surface_backdrop(fig, ax1, pad_x=0.095, pad_y_top=0.065, pad_y_bot=0.055)
    _add_surface_backdrop(fig, ax2, pad_x=0.095, pad_y_top=0.065, pad_y_bot=0.075)

    benches = ["jfleg", "wi_locness", "coedit"]
    bench_labels = ["JFLEG\n(n=747)", "W&I+LOCNESS\n(n=747)", "CoEdIT\n(n=747)"]
    base_gleu = [_m("qwen3_4b_base_nothink", b, "gleu") for b in benches]
    rule_gleu = [_m("qwen3_4b_heuristic_gated", b, "gleu") for b in benches]
    judge_gleu = [_m("qwen3_4b_neural_hybrid", b, "gleu") for b in benches]

    if lang == "ko":
        ax1.set_title("8칩 Qwen3-4B 전체 벤치마크 GLEU (n=747)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("GLEU (높을수록 우수)")
        ax2.set_title("2칩(1B) vs 8칩(4B) tpu-sync 가중치 동기화 시간 (초)", loc="left", fontsize=11.1, fontweight="bold", pad=12)
        ax2.set_ylabel("초 / 스텝 (낮을수록 우수)")
        lbl_base, lbl_rule, lbl_judge = "Base (no-think)", "Multi-Obj Rules", "Rules + Judges"
        sync_cats = ["Gemma 3 1B\n2 x v6e-1 (2 GB)", "Qwen3-4B (Rules)\n2 x v6e-4 (8 GB)", "Qwen3-4B (Judges)\n2 x v6e-4 (8 GB)"]
    else:
        ax1.set_title("8-Chip Qwen3-4B Full Benchmark GLEU (n=747)", loc="left", fontsize=11.3, fontweight="bold", pad=12)
        ax1.set_ylabel("GLEU (Higher is Better)")
        ax2.set_title("Flat tpu-sync Latency Across 4x Model Scale (s/step)", loc="left", fontsize=11.1, fontweight="bold", pad=12)
        ax2.set_ylabel("Seconds / Step (Lower is Better)")
        lbl_base, lbl_rule, lbl_judge = "Base (no-think)", "Multi-Obj Rules", "Rules + Judges"
        sync_cats = ["Gemma 3 1B\n2 x v6e-1 (2 GB)", "Qwen3-4B (Rules)\n2 x v6e-4 (8 GB)", "Qwen3-4B (Judges)\n2 x v6e-4 (8 GB)"]

    x = np.arange(len(benches))
    w = 0.24
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 78)
    ax1.set_yticks([0, 20, 40, 60])
    _draw_rounded_bars(ax1, x - w - 0.015, base_gleu, w * 0.92, [SERIES_LIGHT] * 3, [(f"{v:.1f}", False) for v in base_gleu], label_fontsize=7.8)
    _draw_rounded_bars(ax1, x, rule_gleu, w * 0.92, [SERIES_MID] * 3, [(f"{v:.1f}", False) for v in rule_gleu], label_fontsize=7.8)
    _draw_rounded_bars(ax1, x + w + 0.015, judge_gleu, w * 0.92, [INK_DARK] * 3, [(f"{v:.1f}", True) for v in judge_gleu], label_fontsize=8.0)
    ax1.set_xticks(x, bench_labels, fontsize=9.2, fontweight="semibold")
    ax1.legend(
        handles=[
            patches.Patch(facecolor=SERIES_LIGHT, edgecolor="none", label=lbl_base),
            patches.Patch(facecolor=SERIES_MID, edgecolor="none", label=lbl_rule),
            patches.Patch(facecolor=INK_DARK, edgecolor="none", label=lbl_judge),
        ],
        frameon=False,
        loc="upper right",
        ncol=3,
        fontsize=8.0,
    )
    style_axes(ax1, "y")

    sync_vals = [1.67, 1.64, 1.66]
    x2 = np.arange(3)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 2.65)
    ax2.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    _draw_rounded_bars(
        ax2,
        x2,
        sync_vals,
        0.44,
        [SERIES_MID, "#374151", INK_DARK],
        [(f"{v:.2f}s", True) for v in sync_vals],
        label_fontsize=9.2,
    )
    ax2.set_xticks(x2, sync_cats, fontsize=8.8, fontweight="semibold")
    style_axes(ax2, "y")

    save_round_square(fig, output)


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
    print(f"Generated borderless round-square charts in {args.output_dir} (lang={args.lang})")


if __name__ == "__main__":
    main()
