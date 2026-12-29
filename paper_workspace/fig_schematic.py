import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "hatch.linewidth": 0.5,
    }
)

BLUE, ORANGE, GREEN, VERMILLION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#999999"
CLASS_COLOUR = {"LRR-NT": BLUE, "LRR1": ORANGE, "LRRv": GREEN, "CP": GREY, "LRR-CT": VERMILLION}
CLASS_HATCH = {"LRR-NT": None, "LRR1": "//", "LRRv": "..", "CP": "\\\\", "LRR-CT": "xx"}
SEGMENT_LENGTH = {"LRR-NT": 31, "LRR1": 18, "LRRv": 24, "CP": 11}
CT_LENGTH_SHOWN = 40
CHAIN_X0, CHAIN_SCALE, CHAIN_GAP = 10, 0.477, 1.0


def tint(colour, keep=0.28):
    return tuple(1 - keep * (1 - channel) for channel in to_rgb(colour))


def draw_box(ax, x, y, w, h, label, cls=None, fontsize=8, facecolor="white",
             edgecolor="black", hatch=None, lw=0.8, alpha=1.0, linestyle="-", color="black"):
    if cls is not None:
        facecolor, edgecolor, hatch = tint(CLASS_COLOUR[cls]), CLASS_COLOUR[cls], CLASS_HATCH[cls]
    rounding = min(0.8, h / 4)
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                           facecolor=facecolor, edgecolor=edgecolor, hatch=hatch, lw=lw,
                           alpha=alpha, linestyle=linestyle, zorder=3)
    ax.add_patch(patch)
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fontsize,
                color=color, alpha=alpha, zorder=4,
                bbox={"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.85 * alpha}
                if hatch else None)
    return patch


def draw_arrow(ax, start, end, rad=0.0, lw=0.9, colour="black", alpha=1.0, style="arc3",
               heads="-|>", zorder=5):
    connection = f"arc3,rad={rad}" if style == "arc3" else style
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=heads, connectionstyle=connection,
                                 mutation_scale=8, lw=lw, color=colour, alpha=alpha,
                                 shrinkA=1.5, shrinkB=1.5, zorder=zorder))


def chain_layout(classes, x0=CHAIN_X0, scale=CHAIN_SCALE, gap=CHAIN_GAP, ct_length=CT_LENGTH_SHOWN):
    segments, x = [], x0
    for cls in classes:
        width = scale * (ct_length if cls == "LRR-CT" else SEGMENT_LENGTH[cls])
        segments.append((cls, x, width))
        x += width + gap
    return segments


def draw_chain(ax, segments, y, h, labels=None):
    labels = labels or [cls for cls, _, _ in segments]
    for (cls, x, w), label in zip(segments, labels):
        draw_box(ax, x, y, w, h, label, cls=cls)


def draw_mini_chain(ax, x, y, n_v, ct_length=40, h=2.4, scale=0.12, gap=0.3, alpha=1.0):
    classes = ["LRR-NT", "LRR1"] + ["LRRv"] * n_v + ["CP", "LRR-CT"]
    for cls, seg_x, w in chain_layout(classes, x0=x, scale=scale, gap=gap, ct_length=ct_length):
        ax.add_patch(Rectangle((seg_x, y), w, h, facecolor=CLASS_COLOUR[cls], edgecolor="none",
                               alpha=alpha, zorder=3))
    return x + sum(w + gap for _, _, w in chain_layout(classes, x0=x, scale=scale, gap=gap, ct_length=ct_length)) - gap


def draw_cassette(ax, ax_x, y, classes, pad=0.7, scale=CHAIN_SCALE, h=5):
    segments = chain_layout(classes, x0=ax_x, scale=scale, ct_length=CT_LENGTH_SHOWN)
    draw_chain(ax, segments, y, h)
    right = segments[-1][1] + segments[-1][2]
    ax.add_patch(FancyBboxPatch((ax_x - pad, y - pad), right - ax_x + 2 * pad, h + 2 * pad,
                                boxstyle="round,pad=0,rounding_size=1.2", facecolor="none",
                                edgecolor="#444444", lw=0.6, zorder=2))
    return ax_x, right


def panel_letter(ax, letter, ymax):
    ax.text(0, ymax, letter, fontsize=10, fontweight="bold", ha="left", va="top")


def panel_a(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    panel_letter(ax, "A", 40)
    chain_y, chain_h = 2, 5
    segments = chain_layout(["LRR-NT", "LRR1", "LRRv", "LRRv", "LRRv", "CP", "LRR-CT"])
    draw_chain(ax, segments, chain_y, chain_h)
    ax.text(CHAIN_X0 - 1, chain_y + chain_h / 2, "molecule", ha="right", va="center")
    ax.text(CHAIN_X0 - 1, chain_y - 0.6, "length", ha="right", va="top", fontsize=6.5, color="#444444")
    for cls, x, w in segments:
        length = "varies" if cls == "LRR-CT" else str(SEGMENT_LENGTH[cls])
        ax.text(x + w / 2, chain_y - 0.6, length, ha="center", va="top", fontsize=6.5, color="#444444")

    ax.add_patch(FancyBboxPatch((28, 17), 71, 19.5, boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="none", edgecolor=GREY, lw=0.7, linestyle=(0, (3, 2))))
    ax.text(30, 36, "germline donor cassettes", ha="left", va="top", fontsize=7.5, style="italic", color="#444444")

    v1_x, v2_x, v3_x, ct_x = segments[2][1], segments[3][1], segments[4][1], segments[6][1]
    v_w, ct_w = segments[2][2], segments[6][2]
    pair_left, pair_right = draw_cassette(ax, v1_x + 0.6, 20, ["LRRv", "LRRv"])
    draw_cassette(ax, 36, 28.5, ["LRR1"])
    single_left, single_right = draw_cassette(ax, v3_x + 4, 28.5, ["LRRv"])
    ct_left, ct_right = draw_cassette(ax, ct_x - 1, 28.5, ["LRR-CT"])

    pair_mid = (pair_left + pair_right) / 2
    draw_arrow(ax, (pair_mid, 19.2), (pair_mid - 0.6, chain_y + chain_h + 2.0), rad=0.08, lw=1.4)
    bracket_y = chain_y + chain_h + 0.9
    ax.plot([v1_x, v1_x, v2_x + v_w, v2_x + v_w], [bracket_y - 0.6, bracket_y, bracket_y, bracket_y - 0.6],
            color="black", lw=0.9, solid_capstyle="round")
    draw_arrow(ax, ((single_left + single_right) / 2, 27.7), (v3_x + v_w / 2, chain_y + chain_h + 0.5), rad=0.18)
    draw_arrow(ax, ((ct_left + ct_right) / 2, 27.7), (ct_x + ct_w / 2, chain_y + chain_h + 0.5), rad=-0.12)

    ax.text(v1_x - 1.5, 12.8, "a multiplex cassette copied\nwhole fills two adjacent\nLRRv positions at once",
            ha="right", va="center", fontsize=7, linespacing=1.15)
    ax.text(single_right - 2.0, 14.3, "copy", ha="left", va="center", fontsize=6.5, color="#444444")


def panel_b(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    panel_letter(ax, "B", 33)
    chain_y, chain_h = 24, 5
    token_y, token_h = 11.5, 5
    segments = chain_layout(["LRR-NT", "LRR1", "LRRv", "LRRv", "LRRv", "CP", "LRR-CT"])
    v_labels = [r"LRRv$_a$", r"LRRv$_b$", r"LRRv$_a$"]
    draw_chain(ax, segments, chain_y, chain_h, labels=["LRR-NT", "LRR1", *v_labels, "CP", "LRR-CT"])
    ax.text(CHAIN_X0 - 1, chain_y + chain_h / 2, "molecule", ha="right", va="center")

    token_ids = ["3", "5", "7", "12", "7", "2", "41"]
    for (cls, x, w), token in zip(segments, token_ids):
        draw_arrow(ax, (x + w / 2, chain_y - 0.4), (x + w / 2, token_y + token_h + 0.4), lw=0.7,
                   colour="#444444", zorder=1)
        draw_box(ax, x, token_y, w, token_h, token, lw=0.6)
    ax.text(CHAIN_X0 - 1, token_y + token_h / 2, "token", ha="right", va="center")
    ax.text(50, (chain_y + token_y + token_h) / 2, "cluster by sequence identity, per fold",
            ha="center", va="center", fontsize=7.5, zorder=6,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#444444", "lw": 0.6})

    v1_x, v3_x, v_w = segments[2][1], segments[4][1], segments[2][2]
    ax.text((v1_x + v3_x + v_w) / 2, token_y - 0.5,
            r"same sequence, same token (LRRv$_a$ → 7); different sequence, different token (LRRv$_b$ → 12)",
            ha="center", va="top", fontsize=6.5, color="#222222")

    v_len, label_x = SEGMENT_LENGTH["LRRv"] * CHAIN_SCALE, 23
    bar_h = 1.9
    ax.text(label_x, 7.0, "LRRv", ha="right", va="center", fontsize=6.5)
    for i in range(3):
        ax.add_patch(Rectangle((24 + i * (v_len + 1), 7.0 - bar_h / 2), v_len, bar_h,
                               facecolor=tint(GREEN), edgecolor=GREEN, hatch="..", lw=0.6, zorder=3))
    ax.text(24 + 3 * (v_len + 1) + 1, 7.0, "every LRRv token is 24 aa", ha="left", va="center", fontsize=6.5)
    ax.text(label_x, 3.8, "LRR-CT", ha="right", va="center", fontsize=6.5)
    x = 24
    for width in (13, 18, 24):
        ax.add_patch(Rectangle((x, 3.8 - bar_h / 2), width, bar_h, facecolor=tint(VERMILLION),
                               edgecolor=VERMILLION, hatch="xx", lw=0.6, zorder=3))
        x += width + 1
    ax.text(x + 1, 3.8, "LRR-CT tokens vary in length", ha="left", va="center", fontsize=6.5)
    ax.text(50, 0.9, "so an LRR-CT token carries length information and an LRRv token cannot",
            ha="center", va="center", fontsize=7, style="italic")


def panel_c(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    panel_letter(ax, "C", 40)
    ax.text(15, 38, "fit", ha="center", va="center", fontweight="bold")
    ax.text(76, 38, "check", ha="center", va="center", fontweight="bold")

    mini_scale = 0.09
    train_ys = [33, 29.5, 26, 22.5, 19]
    for index, (y, n_v, ct_len) in enumerate(zip(train_ys, [3, 1, 2, 3, 2], [40, 55, 35, 48, 60]), start=1):
        ax.text(3, y + 1.2, str(index), ha="right", va="center", fontsize=7)
        draw_mini_chain(ax, 4.5, y, n_v, ct_length=ct_len, scale=mini_scale)
    ax.plot([24.5, 25.5, 25.5, 24.5], [35.4, 35.4, 19, 19], color="black", lw=0.7)
    model_x, model_y, model_w, model_h = 28, 22, 21, 10
    draw_arrow(ax, (25.5, 27.2), (model_x, 27.2))
    draw_box(ax, model_x, model_y, model_w, model_h, "autoregressive\nmodel over tokens", fontsize=7.5, lw=1.0)

    ax.add_patch(FancyBboxPatch((1.5, 6.5), 25, 6.5, boxstyle="round,pad=0,rounding_size=1",
                                facecolor="none", edgecolor=GREY, lw=0.7, linestyle=(0, (3, 2))))
    ax.text(3, 10.7, "6", ha="right", va="center", fontsize=7)
    draw_mini_chain(ax, 4.5, 9.5, 2, ct_length=45, scale=mini_scale)
    ax.text(4.5, 8.2, "held-out animal, never fitted", ha="left", va="center", fontsize=6.5, color="#444444")

    gen_x, gen_w = 53, 18
    ax.add_patch(FancyBboxPatch((gen_x - 1, 21), gen_w + 2, 13, boxstyle="round,pad=0,rounding_size=1",
                                facecolor="none", edgecolor=GREY, lw=0.7))
    ax.text(gen_x + gen_w / 2, 34.8, "generated molecules", ha="center", va="bottom", fontsize=7)
    for y, n_v, ct_len in zip([31, 28, 25, 22], [2, 3, 1, 2], [38, 50, 44, 58]):
        draw_mini_chain(ax, gen_x, y, n_v, ct_length=ct_len, scale=mini_scale)
    draw_arrow(ax, (model_x + model_w, 27.2), (gen_x - 1, 27.2))

    est_x, est_y, est_w, est_h = 74, 20, 13, 9
    draw_box(ax, est_x, est_y, est_w, est_h, "independent\nestimator\n(never fitted)", fontsize=7, lw=1.0)
    draw_arrow(ax, (gen_x + gen_w + 1, 26.5), (est_x, 26.5))
    draw_arrow(ax, (26.5, 9.75), (est_x + 4, est_y), style="angle,angleA=0,angleB=90,rad=1.5")

    shuffled_alpha = 0.45
    draw_box(ax, gen_x - 1, 1, gen_w + 2, 7, "model fit to\nshuffled corpus,\nits molecules", fontsize=6.5,
             edgecolor=GREY, alpha=shuffled_alpha, color="#444444")
    draw_arrow(ax, (gen_x + gen_w + 1, 4.5), (est_x + 8.5, est_y), style="angle,angleA=0,angleB=90,rad=1.5",
               colour=GREY, alpha=shuffled_alpha)

    out_x, out_w, out_h = 89.5, 10.5, 4.6
    draw_box(ax, out_x, 30, out_w, out_h, "score of\ngenerated", fontsize=6, lw=0.6)
    draw_box(ax, out_x, 15, out_w, out_h, "score of\nheld-out animal", fontsize=6, lw=0.6)
    draw_box(ax, out_x, 3, out_w, out_h, "score ≈ 0", fontsize=6, lw=0.6, edgecolor=GREY,
             alpha=shuffled_alpha, color="#444444")
    draw_arrow(ax, (est_x + est_w, est_y + est_h - 1.5), (out_x, 32.3), rad=-0.15)
    draw_arrow(ax, (est_x + est_w, est_y + 2.5), (out_x, 17.3), rad=0.15)
    draw_arrow(ax, (est_x + 11.5, est_y), (out_x, 5.3), style="angle,angleA=-90,angleB=180,rad=1.5",
               colour=GREY, alpha=shuffled_alpha)
    draw_arrow(ax, (out_x + out_w / 2, 19.6), (out_x + out_w / 2, 30), heads="<|-|>", lw=1.0)
    ax.text(out_x + out_w / 2, 24.8, "compare", ha="center", va="center", fontsize=6.5, zorder=6,
            bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_heights = [40, 33, 40]
    units_per_inch = 100 / 6.8
    fig_height = sum(panel_heights) / units_per_inch + 0.6
    fig, axes = plt.subplots(3, 1, figsize=(6.8, fig_height),
                             gridspec_kw={"height_ratios": panel_heights, "hspace": 0.12})
    for ax, draw in zip(axes, [panel_a, panel_b, panel_c]):
        draw(ax)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
    fig.savefig(out_dir / "fig_schematic.pdf")
    fig.savefig(out_dir / "fig_schematic.png", dpi=600)


if __name__ == "__main__":
    main()
