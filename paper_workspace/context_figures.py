"""Render the context comparison at the TMLR text width (6.5 inches)."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, PathPatch, Rectangle, Wedge

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "context_study" / "local"
OUT = HERE / "figures"
INK, MUTED, LINE = "#162D40", "#42586B", "#CCD6DD"
TEAL, RUST, PALE = "#006E6A", "#B4442A", "#EAF1F4"


def save(fig, name):
    fig.canvas.draw()
    boxes = [ax.get_window_extent().get_points() * 72 / fig.dpi for ax in fig.axes]
    if len(boxes) == 2:
        left, right = boxes
        if (
            not np.allclose(left[:, 1], right[:, 1], atol=1.5)
            or not np.isclose(
                np.diff(left[:, 0]), np.diff(right[:, 0]), atol=1.5
            ).item()
        ):
            raise ValueError(f"Panel alignment changed in {name}")
    for label in fig.findobj(mpl.text.Text):
        if label.get_visible() and label.get_text() and label.get_fontsize() < 5:
            raise ValueError(f"Small text in {name}")
    print(name, np.round(boxes, 2).tolist())
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)


def biology():
    """Schematic scales only. The repeated letters refer to modules in sequence order."""
    fig = plt.figure(figsize=(6.5, 2.02))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 468), ylim=(0, 145.44))
    ax.axis("off")
    for x, letter, title in [
        (3, "a", "Sea lamprey larva"),
        (165, "b", "B-like lymphocyte"),
        (320, "c", "VLRB repeat domain"),
    ]:
        ax.text(x, 130, letter, fontsize=11, weight="bold")
        ax.text(x + 14, 130, title, weight="bold", fontsize=9)
    # A larval oral hood, seven gill openings and a tapered fin fold.
    t = np.linspace(0, 1, 400)
    x = 7 + 140 * t
    y = 77 + 16 * np.sin(2 * np.pi * t - 0.36)
    w = (7.6 + 1.4 * np.exp(-(((t - 0.18) / 0.15) ** 2))) * (1 - t**2.6) ** 0.72
    w *= np.minimum(1, np.sqrt(t * 29))
    top = y + w
    fin = 4.2 * np.sin(np.pi * np.clip((t - 0.60) / 0.4, 0, 1)) ** 1.4
    ax.fill_between(x, top - 0.5, top + fin, fc=PALE, ec=MUTED, lw=0.5)
    ax.fill_between(x, y - w - fin * 0.66, y - w + 0.3, fc=PALE, ec=MUTED, lw=0.5)
    ax.fill_between(x, y - w, top, fc="#ADC4CD", ec=INK, lw=0.8)
    ax.fill_between(x, y - w * 0.90, y - w * 0.27, fc="#E1ECEF", lw=0)
    ax.plot(x, y + 0.50 * w, color=MUTED, lw=0.65)
    for i in range(113, 380, 8):
        ax.plot(
            x[i] + np.array([0, 1.4, 0]),
            y[i] + w[i] * np.array([0.41, 0.02, -0.26]),
            color=MUTED,
            lw=0.37,
        )
    for i in range(51, 105, 8):
        ax.add_patch(Ellipse((x[i], y[i] - 1), 1.2, 2.9, angle=-12, fc=INK))
    ax.plot([7.3, 12, 15], [70.4, 71.7, 74], lw=0.8, color=INK)
    ax.plot([11.7, 14.5], [69.3, 71.7], lw=0.6, color=MUTED)
    ax.add_patch(Circle((20, 79.8), 0.65, fc=MUTED))
    # The cell and receptor icons illustrate the identity of the molecule.
    cx, cy = 224, 76
    for radius, face, edge in [(32, "white", MUTED), (30, PALE, "#93AAB6")]:
        ax.add_patch(Circle((cx, cy), radius, fc=face, ec=edge, lw=0.85))
    ax.add_patch(Circle((cx - 4, cy - 2), 22, fc="#ACBFCB", ec=MUTED, lw=0.7))
    for angle in np.arange(0, 360, 30):
        dx, dy = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        color = TEAL if angle == 0 else MUTED
        ax.plot(
            [cx + 32 * dx, cx + 36 * dx],
            [cy + 32 * dy, cy + 36 * dy],
            color=color,
            lw=1,
        )
        ax.add_patch(
            Wedge(
                (cx + 40 * dx, cy + 40 * dy),
                4.7,
                angle + 93,
                angle + 267,
                width=2.2,
                fc=color,
            )
        )
    ax.add_patch(Circle((cx + 40, cy), 8, ec=TEAL, fc="none", lw=0.85))
    for sign in [-1, 1]:
        ax.plot(
            [271, 320],
            [cy + sign * 5, cy + sign * 29],
            color="#8AA0AC",
            lw=0.75,
            ls=(0, (3, 2)),
        )
    # Same sequence order as in the prediction diagram.
    cx, cy = 390, 106
    for i, color in enumerate([INK, INK, TEAL, TEAL, TEAL, TEAL, MUTED, MUTED]):
        start = 180 + 22.5 * i
        ax.add_patch(Wedge((cx, cy), 58, start + 0.5, start + 22, width=25, fc=color))
        if 2 <= i <= 5:
            theta = np.deg2rad(start + 11.25)
            ax.text(
                cx + 45.5 * np.cos(theta),
                cy + 45.5 * np.sin(theta),
                "ABCD"[i - 2],
                va="center",
                ha="center",
                color="white",
                weight="bold",
                fontsize=9.5,
            )
    for px, label in [(344, "N-terminus"), (436, "C-terminus")]:
        ax.text(px, 111, label, ha="center", fontsize=7.3, color=MUTED)
    for px, txt in [
        (77, "Six larvae contributed\nreceptor sequences."),
        (225, "These cells display VLRB\non their surface."),
        (390, "Each letter labels one\nvariable repeat."),
    ]:
        ax.text(px, 13, txt, ha="center", va="center", fontsize=8.3, linespacing=1.25)
    save(fig, "context_biology")


def design():
    fig = plt.figure(figsize=(6.5, 4.25))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-6, 474), ylim=(-138, 176))
    ax.axis("off")
    x = [109, 156, 206, 253, 300, 347, 394, 441]
    labels = ["LRR-NT", "LRR1", "A", "B", "C", "D", "CP", "LRR-CT"]
    ax.text(2, 158, "a", weight="bold", fontsize=11)
    for a, b, title in [
        (0, 1, "Upstream"),
        (2, 5, "Four variable repeats"),
        (6, 7, "Downstream"),
    ]:
        ax.text((x[a] + x[b]) / 2, 158, title, ha="center", weight="bold")
        ax.plot([x[a] - 22, x[b] + 22], [152, 152], color=MUTED, lw=0.65)
    ax.text(17, 136, "Example", weight="bold", va="center")
    colors = [INK, INK, TEAL, TEAL, RUST, TEAL, MUTED, MUTED]
    ax.plot([x[0], x[-1]], [136, 136], color=INK, lw=1, zorder=0)
    for i, label in enumerate(labels):
        color = colors[i]
        ax.add_patch(Rectangle((x[i] - 20, 126), 40, 20, color=color, lw=0))
        ax.text(
            x[i],
            136,
            label,
            color="white",
            ha="center",
            va="center",
            fontsize=8 if len(label) > 1 else 9.5,
            weight="bold" if len(label) == 1 else "normal",
        )
    ax.text(2, 92, "b", weight="bold", fontsize=11)
    ax.text(17, 92, "Model inputs", weight="bold")
    ax.text(x[4], 92, "Predict C", ha="center", color=RUST, weight="bold")
    ax.annotate(
        "",
        xy=(x[4], 105),
        xytext=(x[4], 123),
        arrowprops={"arrowstyle": "-|>", "color": RUST, "lw": 0.8, "shrinkB": 0},
    )
    ax.text(x[2], 92, "Repeat 1", ha="center", color=MUTED, fontsize=8)
    ax.text(x[3], 92, "Repeat 2", ha="center", color=MUTED, fontsize=8)
    ax.text(x[6], 92, "Later identities", ha="center", color=MUTED, fontsize=8)
    for y, name, history, n in [
        (70, "T0", "None", 0),
        (40, "T1", "Previous", 1),
        (10, "Tfull", "All", 2),
    ]:
        ax.text(2, y, name, va="center", weight="bold")
        ax.text(33, y, history, va="center", color=MUTED)
        for i in range(4):
            hidden = 2 <= i < 4 - n
            bg = "white" if hidden else INK if i < 2 else TEAL
            ax.add_patch(
                Rectangle(
                    (x[i] - 20, y - 10),
                    40,
                    20,
                    fc=bg,
                    ec=MUTED if hidden else "none",
                    ls=(0, (3, 2)),
                    lw=0.65,
                )
            )
            ax.text(
                x[i],
                y,
                "masked" if hidden else labels[i],
                va="center",
                ha="center",
                color=MUTED if hidden else "white",
                fontsize=7.5 if hidden else 8 if i < 2 else 9.5,
                weight="normal" if hidden or i < 2 else "bold",
            )
        ax.add_patch(
            Rectangle((x[4] - 20, y - 10), 40, 20, fc="#FBECE6", ec=RUST, lw=0.7)
        )
        ax.text(
            x[4],
            y,
            "?",
            ha="center",
            va="center",
            weight="bold",
            fontsize=11,
            color=RUST,
        )
        ax.add_patch(Rectangle((x[5] - 20, y - 10), 134, 20, fc=PALE))
        ax.text(x[6], y, "excluded", ha="center", va="center", color=MUTED, fontsize=8)
    ax.plot([2, 462], [-16, -16], lw=0.65, color=LINE)
    ax.text(2, -37, "c", weight="bold", fontsize=11)
    ax.text(17, -37, "Train on five larvae", weight="bold")
    ax.plot([168, 168], [-122, -31], lw=0.65, color=LINE)
    ax.text(185, -37, "Test on the sixth larva", weight="bold")
    for start, y, sequence, note in [
        (26, -73, "ABXD", ""),
        (195, -60, "ABCD", "Private, familiar prefix"),
        (195, -87, "PQCD", "Private, new prefix"),
        (195, -114, "ABXD", "Shared, excluded"),
    ]:
        for j, token in enumerate(sequence):
            mid = start + j * 26
            ax.add_patch(
                Rectangle((mid - 10, y - 8), 20, 16, fc=(TEAL, TEAL, RUST, PALE)[j])
            )
            ax.text(
                mid,
                y,
                token,
                ha="center",
                va="center",
                color="white" if j < 3 else MUTED,
                fontsize=8.5,
                weight="bold",
            )
        if note:
            ax.text(302, y, note, fontsize=8.5, va="center")
    ax.text(17, -98, "One training sequence", fontsize=8, color=MUTED)
    save(fig, "context_design")


def primary(report):
    matched = json.loads((DATA / "matched_counts.json").read_text())["groups"][
        "private/j3plus"
    ]
    group = report["groups"]["private/j3plus"]
    if group["targets"] != matched["targets"]:
        raise ValueError("Count and transformer target sets differ")
    animals = list(group["targets"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.45))
    fig.subplots_adjust(left=0.133, right=0.978, wspace=0.235, top=0.765, bottom=0.17)
    for ax, letter, title, contrast, control in zip(
        axes,
        "ab",
        ["Add the previous repeat", "Add all earlier repeats"],
        ["T0-T1", "T1-Tfull"],
        ["C0-C1", "C1-Cfull"],
    ):
        gain = group["gain"][contrast]
        ax.set_title(title, loc="left", pad=21, weight="bold", fontsize=9.5)
        ax.text(
            -0.115, 1.14, letter, transform=ax.transAxes, fontsize=11, weight="bold"
        )
        ax.set_ylim(6.65, -0.53)
        ax.set_yticks(range(7), animals + ["Mean"] if letter == "a" else [])
        ax.axhspan(5.53, 6.65, color=PALE, zorder=-3)
        ax.axvline(0, lw=0.85, color=INK, zorder=-1)
        if letter == "a":
            ax.set_xlim(-0.015, 0.885)
            ax.set_xticks(np.arange(0, 0.81, 0.2))
            ax.text(
                0,
                1.045,
                "None to one preceding label",
                transform=ax.transAxes,
                color=MUTED,
                fontsize=7.5,
            )
        else:
            ax.set_xlim(-0.062, 0.028)
            ax.set_xticks([-0.06, -0.04, -0.02, 0, 0.02])
            ax.text(
                0,
                1.045,
                "One to all  ·  10× zoom",
                transform=ax.transAxes,
                color=MUTED,
                fontsize=7.5,
            )
            threshold = report["threshold_bits"]
            ax.axvline(threshold, lw=0.95, ls=(0, (3, 2)), color=RUST, zorder=-1)
            ax.text(
                threshold,
                1.045,
                "1% gain",
                transform=ax.get_xaxis_transform(),
                fontsize=7.5,
                color=RUST,
                ha="center",
            )
        for i in range(1, 6):
            ax.axhline(i - 0.5, color="#E3E9EE", lw=0.5, zorder=-2)
        for y, animal in enumerate(animals + ["Mean"]):
            offset = 0.24 if animal == "Mean" else 0.165
            if animal == "Mean":
                a, b = gain["mean"], matched["means"][control]
            else:
                estimates = gain["paired_seeds"][animal]
                a, b = gain["animal_means"][animal], matched["gain"][control][animal]
                ax.plot(
                    [min(estimates), max(estimates)],
                    [y - offset] * 2,
                    color=TEAL,
                    lw=1.35,
                )
                ax.scatter(
                    estimates, [y - offset] * 3, s=9, marker="|", color=TEAL, lw=0.8
                )
            ax.scatter(
                a, y - offset, s=24, color=TEAL, zorder=4, edgecolor="white", lw=0.5
            )
            ax.scatter(
                b,
                y + offset,
                s=20,
                marker="D",
                edgecolor=INK,
                facecolor="white",
                lw=1,
                zorder=4,
            )
            if animal == "Mean":
                for v, dy in [(a, -offset), (b, offset)]:
                    ax.annotate(
                        f"{v:+.5f}".replace("-", "−"),
                        xy=(v, y + dy),
                        xytext=(-7, 0),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        weight="bold",
                        fontsize=7.5,
                        color=INK,
                    )
    fig.text(0.553, 0.025, "Reduction in log loss (bits per target)", ha="center")
    handles = [
        mpl.lines.Line2D([], [], color=TEAL, marker="o", ms=5, lw=1.3),
        mpl.lines.Line2D([], [], color=INK, marker="D", ms=4.5, mfc="white", lw=0),
    ]
    fig.legend(
        handles,
        ["Transformer and seed range", "Count model"],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.52, 1.012),
        fontsize=8.2,
    )
    save(fig, "context_gain")


def sensitivity():
    prefix = json.loads((DATA / "prefix.json").read_text())["groups"]
    agreement = json.loads((DATA / "pfam_position.json").read_text())["groups"]
    animals = list(prefix["private"]["n"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    fig.subplots_adjust(left=0.126, right=0.977, wspace=0.225, top=0.78, bottom=0.29)
    sets = [prefix[k] for k in ("private_new", "private_seen", "shared")]
    groups = [prefix["private"], agreement["near/all"], agreement["exact/all"]]
    for ax, letter, title, description, labels, subsets in [
        (
            axes[0],
            "a",
            "Overlap with training",
            "Three distinct groups",
            ["Private\nNew prefix", "Private\nFamiliar prefix", "Shared\nFull match"],
            sets,
        ),
        (
            axes[1],
            "b",
            "Agreement on repeat starts",
            "Nonterminal repeats only",
            ["All private\nsequences", "Within one\nresidue", "Exact\nmatch"],
            groups,
        ),
    ]:
        ax.set_title(title, loc="left", fontsize=9, pad=19, weight="bold")
        ax.text(-0.1, 1.158, letter, transform=ax.transAxes, weight="bold", fontsize=11)
        ax.text(0, 1.05, description, transform=ax.transAxes, color=MUTED, fontsize=7.5)
        columns = [
            g["gain"]["T1-Tfull"] if "T1-Tfull" in g["gain"] else g["gain"]["history"]
            for g in subsets
        ]
        ax.set_xlim(-0.27, 2.27)
        ax.set_ylim(-0.09, 0.09)
        ax.set_xticks(range(3), labels)
        ax.set_yticks([-0.08, -0.04, 0, 0.04, 0.08])
        ax.axhline(0, color=INK, lw=0.8, ls=(0, (3, 2)))
        for animal in animals:
            ax.plot(
                [g["animal_means"][animal] for g in columns],
                "o-",
                color="#8297A7",
                lw=0.72,
                ms=3.2,
            )
        ax.plot(
            [g["mean"] for g in columns],
            "D-",
            color=TEAL,
            lw=1.8,
            ms=5.2,
            mec="white",
            mew=0.65,
        )
        for j, (summary, subgroup) in enumerate(zip(columns, subsets)):
            ax.text(
                j,
                -0.35,
                f"{sum(subgroup['n'].values()):,}",
                ha="center",
                color=MUTED,
                transform=ax.get_xaxis_transform(),
                fontsize=7.5,
            )
            ax.text(
                j,
                -0.49,
                f"{summary['mean']:+.5f}".replace("-", "−"),
                ha="center",
                color=TEAL,
                transform=ax.get_xaxis_transform(),
                fontsize=8,
                weight="bold",
            )
    for label, y in [("Targets", -0.35), ("Mean", -0.49)]:
        axes[0].text(
            -0.04,
            y,
            label,
            transform=axes[0].transAxes,
            ha="right",
            fontsize=7.5,
            color=INK,
            weight="bold",
        )
    axes[0].set_ylabel("Earlier history gain (bits per target)", fontsize=8)
    save(fig, "context_subsets")


def association(report):
    audit_file = HERE.parent / "referee_audit/robustness.json"
    if not audit_file.exists():
        audit_file = HERE.parents[1] / "referee_audit/robustness.json"
    audit = json.loads(audit_file.read_text())
    group = report["groups"]["all/k4_j3plus"]
    animals = list(group["targets"])
    residuals = []
    gains = group["gain"]["T1-Tfull"]["animal_means"]
    for animal in animals:
        entries = audit[animal]["fold"]["unfiltered"]["2"]
        _, count, _, residual = next(row for row in entries if row[0] == 4)
        if count != group["targets"][animal]:
            raise ValueError(f"Unmatched four-repeat population for {animal}")
        residuals.append(residual)
    fig, (paths, table) = plt.subplots(1, 2, figsize=(6.5, 2.55))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.02, wspace=0.105)
    for ax, title in zip(
        (paths, table),
        ("a   Preserve adjacent pairs", "b   Compare the same 31,808 targets"),
    ):
        ax.set(xlim=(0, 216), ylim=(0, 174))
        ax.axis("off")
        ax.text(0, 161, title, weight="bold", fontsize=9.4)
    positions = [54, 90, 153, 189]
    for top, swapped in [(137, False), (70, True)]:
        paths.text(
            0, top - 13, "After" if swapped else "Before", va="center", weight="bold"
        )
        for row, seq in enumerate(("ABCD", "XBYZ")):
            mid = top - 26 * row
            for x, token, color in zip(
                positions, seq, [PALE, INK, (TEAL, RUST)[row], (TEAL, RUST)[row]]
            ):
                paths.add_patch(
                    Rectangle((x - 13, mid - 9), 26, 18, fc=color, zorder=2)
                )
                paths.text(
                    x,
                    mid,
                    token,
                    va="center",
                    ha="center",
                    weight="bold",
                    color=INK if color == PALE else "white",
                )
            for a, b in [(54, 90), (153, 189)]:
                paths.plot([a, b], [mid, mid], color=MUTED, lw=1, zorder=1)
            start = top - 26 * (1 - row) if swapped else mid
            points = [(103, start), (119, start), (124, mid), (140, mid)]
            path = mpl.path.Path(points, [1, 4, 4, 4])
            for color, width in [("white", 4), ((TEAL, RUST)[row], 1.7)]:
                paths.add_patch(PathPatch(path, fc="none", ec=color, lw=width))
    paths.text(0, 14, "Every adjacent pair keeps its count.", fontsize=8.4)
    paths.text(0, 2, "Two steps after A, Y replaces C.", fontsize=8.4, weight="bold")
    for x, heading, unit in [
        (1, "Animal", ""),
        (93, "Within animal", "Excess MI (bits/pair)"),
        (176, "Across animals", "Gain (bits/target)"),
    ]:
        table.text(
            x,
            140,
            heading,
            ha="left" if x == 1 else "center",
            weight="bold",
            fontsize=8.2,
        )
        table.text(x, 129, unit, ha="center", fontsize=7.3, color=MUTED)
    table.plot([0, 215], [124, 124], color=LINE, lw=0.7)
    table.axhspan(16, 32, color=PALE, zorder=-1)
    for i, animal in enumerate(animals + ["Mean"]):
        y = 115 - 14.5 * i - (4 if i == 6 else 0)
        weight = "bold" if i == 6 else "normal"
        table.text(1, y, animal, va="center", weight=weight, fontsize=8)
        a = residuals[i] if i < 6 else np.mean(residuals)
        b = gains[animal] if i < 6 else group["gain"]["T1-Tfull"]["mean"]
        for x, v in [(93, a), (176, b)]:
            table.text(
                x,
                y,
                f"{v:+.5f}".replace("-", "−"),
                ha="center",
                va="center",
                weight=weight,
                fontsize=8,
                color=INK,
            )
    table.text(1, 3, "Positive", fontsize=8, weight="bold")
    for x, values in [(93, residuals), (176, list(gains.values()))]:
        table.text(
            x,
            3,
            f"{sum(v > 0 for v in values)} of {len(values)}",
            ha="center",
            fontsize=8,
            weight="bold",
        )
    save(fig, "context_relink")


if __name__ == "__main__":
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlesize": 9,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": LINE,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "xtick.major.size": 2,
            "ytick.major.size": 0,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    biology()
    design()
    report = json.loads((DATA / "paired.json").read_text())
    primary(report)
    association(report)
    sensitivity()
