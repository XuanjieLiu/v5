#!/usr/bin/env python3
"""Render the reproducible AGUSA/BiFOA architecture figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, RegularPolygon


INK = "#17212B"
MUTED = "#586675"
DATA = "#2767A5"
DATA_FILL = "#EAF2FA"
TRAIN = "#16815D"
TRAIN_FILL = "#DDF3E7"
FROZEN = "#607284"
FROZEN_FILL = "#E9EEF3"
PRED = "#C34238"
PRED_FILL = "#FCE8E6"
TARGET = "#A66B00"
TARGET_FILL = "#FFF0CA"
LIGHT_LINE = "#CBD5DF"


def module(ax, xy, width, height, title, subtitle, *, trainable):
    edge = TRAIN if trainable else FROZEN
    face = TRAIN_FILL if trainable else FROZEN_FILL
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.014",
        linewidth=2.2,
        edgecolor=edge,
        facecolor=face,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height * 0.60,
        title,
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=INK,
        zorder=7,
    )
    ax.text(
        xy[0] + width / 2,
        xy[1] + height * 0.29,
        subtitle,
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED,
        zorder=7,
    )
    status = "TRAINABLE" if trainable else "FROZEN"
    ax.text(
        xy[0] + 0.012,
        xy[1] + height - 0.014,
        status,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color=edge,
        zorder=7,
    )


def tensor(ax, center, label, *, width=0.060, height=0.072, fontsize=11.5):
    patch = Ellipse(
        center,
        width,
        height,
        linewidth=2.2,
        edgecolor=DATA,
        facecolor=DATA_FILL,
        zorder=4,
    )
    ax.add_patch(patch)
    ax.text(
        *center,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=DATA,
        zorder=7,
    )


def objective(ax, center, width, height, title, formula, *, color, face):
    patch = Ellipse(
        center,
        width,
        height,
        linewidth=2.5,
        edgecolor=color,
        facecolor=face,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        center[0],
        center[1] + 0.019,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=color,
        zorder=7,
    )
    ax.text(
        center[0],
        center[1] - 0.022,
        formula,
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        zorder=7,
    )


def arrow(
    ax,
    start,
    end,
    *,
    color=DATA,
    width=2.6,
    dashed=False,
    rad=0.0,
    label=None,
    label_xy=None,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=22,
        linewidth=width,
        linestyle="--" if dashed else "-",
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=1,
        shrinkB=1,
        zorder=6,
    )
    ax.add_patch(patch)
    if label is not None and label_xy is not None:
        ax.text(
            *label_xy,
            label,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
            zorder=8,
        )


def stop_gradient(ax, center, *, color):
    patch = RegularPolygon(
        center,
        numVertices=8,
        radius=0.020,
        orientation=0.393,
        edgecolor=color,
        facecolor="white",
        linewidth=2,
        zorder=8,
    )
    ax.add_patch(patch)
    ax.text(
        *center,
        "SG",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=color,
        zorder=9,
    )


def page_stack(ax):
    for offset, face in ((0.018, "#EEF3F7"), (0.009, "#F6F8FA"), (0.0, "white")):
        x0 = 0.035 + offset
        y0 = 0.635 + offset * 0.45
        polygon = Polygon(
            [[x0, y0], [x0 + 0.105, y0], [x0 + 0.115, y0 + 0.145], [x0 + 0.010, y0 + 0.145]],
            closed=True,
            linewidth=1.8,
            edgecolor=DATA,
            facecolor=face,
            zorder=2 + int(offset == 0),
        )
        ax.add_patch(polygon)
    letters = (("A", "#E78AA0"), ("H", "#20B9BD"), ("U", "#D8A52C"))
    for index, (letter, color) in enumerate(letters):
        ax.text(
            0.060 + index * 0.030,
            0.690,
            letter,
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color=color,
            zorder=7,
        )
    ax.text(0.098, 0.610, "OOD page data", ha="center", fontsize=11.5, fontweight="bold", color=DATA)
    ax.text(0.098, 0.583, "26 fragments, one unseen style", ha="center", fontsize=9.2, color=MUTED)


def legend_arrow(ax, x, y, color, text, *, dashed=False):
    arrow(ax, (x, y), (x + 0.050, y), color=color, width=2.5, dashed=dashed)
    ax.text(x + 0.060, y, text, ha="left", va="center", fontsize=9.2, color=INK)


def render(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(18, 9.5), facecolor="white")
    ax.set_xlim(0, 1.025)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.035,
        0.955,
        "Arithmetic-Guided Unseen-Style Adaptation (AGUSA)",
        fontsize=23,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax.text(
        0.035,
        0.907,
        "BiFOA adapts only the V3 visual content encoder while the learned symbolic operator stays fixed",
        fontsize=12.5,
        color=MUTED,
        va="top",
    )

    page_stack(ax)
    module(ax, (0.185, 0.625), 0.130, 0.175, "V3 encoder", "visual trunk + content head", trainable=True)
    module(ax, (0.355, 0.625), 0.115, 0.175, "source VQ", "K=26 codebook", trainable=False)

    # A dashed oval denotes a tuple of data, not a model component.
    triplet_group = Ellipse(
        (0.535, 0.690),
        0.090,
        0.250,
        linewidth=1.8,
        linestyle=":",
        edgecolor=DATA,
        facecolor="none",
        zorder=2,
    )
    ax.add_patch(triplet_group)
    ax.text(0.535, 0.830, "same-page triplet", ha="center", fontsize=9.5, color=DATA, fontweight="bold")
    tensor(ax, (0.535, 0.765), "c_a")
    tensor(ax, (0.535, 0.690), "c_b")
    tensor(ax, (0.535, 0.615), "c_c")

    module(ax, (0.610, 0.685), 0.110, 0.140, "plus-net", "pretrained dynamics", trainable=False)
    tensor(ax, (0.765, 0.755), "z_pred", width=0.060)
    module(ax, (0.810, 0.685), 0.105, 0.140, "VQ + STE", "nearest source atom", trainable=False)
    tensor(ax, (0.970, 0.755), "pred_vq", width=0.066, fontsize=9.5)

    objective(
        ax,
        (0.745, 0.425),
        0.330,
        0.125,
        "Prediction-direction loss",
        "L_pred = MSE + L1(pred_vq, stopgrad(c_c))",
        color=PRED,
        face=PRED_FILL,
    )
    objective(
        ax,
        (0.745, 0.235),
        0.330,
        0.125,
        "Target-direction loss",
        "L_target = w(t) [MSE + L1(stopgrad(pred_vq), c_c)]",
        color=TARGET,
        face=TARGET_FILL,
    )

    # Forward tensor flow.
    arrow(ax, (0.153, 0.710), (0.183, 0.710))
    arrow(ax, (0.317, 0.710), (0.353, 0.710))
    arrow(ax, (0.472, 0.710), (0.502, 0.745), rad=-0.10)
    arrow(ax, (0.472, 0.710), (0.502, 0.690))
    arrow(ax, (0.472, 0.710), (0.502, 0.635), rad=0.10)
    arrow(ax, (0.565, 0.765), (0.608, 0.775), rad=0.04)
    arrow(ax, (0.565, 0.690), (0.608, 0.725), rad=-0.04)
    arrow(ax, (0.722, 0.755), (0.733, 0.755))
    arrow(ax, (0.797, 0.755), (0.808, 0.755))
    arrow(ax, (0.917, 0.755), (0.935, 0.755))

    # Loss construction. SG markers show which endpoint is detached.
    arrow(ax, (0.970, 0.718), (0.855, 0.475), color=PRED, rad=0.10)
    arrow(ax, (0.555, 0.590), (0.635, 0.470), color=PRED, rad=-0.04)
    stop_gradient(ax, (0.590, 0.535), color=PRED)
    arrow(ax, (0.970, 0.718), (0.855, 0.285), color=TARGET, rad=0.16)
    stop_gradient(ax, (0.915, 0.520), color=TARGET)
    arrow(ax, (0.535, 0.578), (0.635, 0.275), color=TARGET, rad=-0.08)

    # Backward paths terminate just outside the encoder border so arrowheads stay visible.
    arrow(
        ax,
        (0.590, 0.425),
        (0.285, 0.615),
        color=PRED,
        width=3.2,
        dashed=True,
        rad=0.22,
        label="gradient through a/b encoder paths",
        label_xy=(0.425, 0.485),
    )
    arrow(
        ax,
        (0.590, 0.235),
        (0.215, 0.615),
        color=TARGET,
        width=3.2,
        dashed=True,
        rad=0.25,
        label="gradient through c encoder path",
        label_xy=(0.385, 0.310),
    )

    # Explicit visual grammar and arrow legend.
    ax.plot([0.035, 0.975], [0.125, 0.125], color=LIGHT_LINE, linewidth=1.4)
    ax.text(0.035, 0.087, "ARROWS", fontsize=8.5, fontweight="bold", color=MUTED, va="center")
    legend_arrow(ax, 0.095, 0.087, DATA, "forward tensor flow")
    legend_arrow(ax, 0.280, 0.087, PRED, "builds L_pred")
    legend_arrow(ax, 0.420, 0.087, TARGET, "builds L_target")
    legend_arrow(ax, 0.575, 0.087, PRED, "L_pred backprop", dashed=True)
    legend_arrow(ax, 0.755, 0.087, TARGET, "L_target backprop", dashed=True)

    ax.text(0.035, 0.036, "SHAPES", fontsize=8.5, fontweight="bold", color=MUTED, va="center")
    ax.add_patch(Ellipse((0.105, 0.036), 0.032, 0.024, edgecolor=DATA, facecolor=DATA_FILL, linewidth=1.7))
    ax.text(0.128, 0.036, "data / tensor", fontsize=9, va="center", color=INK)
    ax.add_patch(FancyBboxPatch((0.235, 0.023), 0.038, 0.026, boxstyle="round,pad=0.004", edgecolor=FROZEN, facecolor=FROZEN_FILL, linewidth=1.7))
    ax.text(0.282, 0.036, "model component", fontsize=9, va="center", color=INK)
    ax.add_patch(Ellipse((0.430, 0.036), 0.052, 0.026, edgecolor=PRED, facecolor=PRED_FILL, linewidth=1.7))
    ax.text(0.464, 0.036, "loss objective", fontsize=9, va="center", color=INK)
    stop_gradient(ax, (0.590, 0.036), color=FROZEN)
    ax.text(0.615, 0.036, "stop-gradient", fontsize=9, va="center", color=INK)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("operation_manual/figures/arithmetic_guided_unseen_style_adaptation.png"),
    )
    args = parser.parse_args()
    render(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
