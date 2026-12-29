#!/usr/bin/env python3
"""Build the manuscript figures from the collected result files.

Every panel reads a JSON written by collect_results.py, collect_model.py,
modelfree_results.py or controls.py, so a figure cannot drift from the numbers in the
text. Output is vector PDF plus 600 dpi PNG for the submission system.

Design constraints, from the PLOS figure guidance: one message per figure, stated in the
first clause of the caption; no gridlines competing with the data; colour that survives
greyscale and common colour-vision deficiency, with shape carrying the same distinction as
hue; and the sample size and unit of inference visible on the panel rather than only in
Methods.
"""
from __future__ import annotations

import argparse
import json
import os

import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito, which is colourblind-safe and distinguishable in greyscale by lightness
BLUE, ORANGE, GREEN, GREY, VERM = "#0072B2", "#E69F00", "#009E73", "#999999", "#D55E00"
ANIMAL_MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.1, "figure.dpi": 150, "savefig.bbox": "tight",
    "pdf.fonttype": 42,   # editable text rather than outlines, which PLOS prefers
})


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"),
                    dpi=600 if ext == "png" else None)
    plt.close(fig)
    print(f"  wrote {name}.pdf and {name}.png")


def panel_label(ax, letter):
    ax.text(-0.26, 1.16, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="left")


def dotplot(ax, groups, values_by_group, ylabel):
    """One dot per animal within each group, so n is visible rather than asserted."""
    for i, g in enumerate(groups):
        vals = values_by_group[g]
        for j, v in enumerate(vals):
            ax.plot(i + (j - len(vals) / 2) * 0.055, v, ANIMAL_MARKERS[j % 6],
                    ms=3.4, color=BLUE, mfc="white", mew=0.8, zorder=3)
        m = sum(vals) / len(vals)
        ax.hlines(m, i - 0.22, i + 0.22, color="black", lw=1.4, zorder=4)
    ax.axhline(0, color=GREY, lw=0.7, ls=":", zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)


def fig_dependence(mf, controls, out_dir):
    """Fig: the dependence, its decay, and that germline linkage does not explain it."""
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))

    ax = axes[0]
    ds = ["d=1", "d=2", "d=3", "d=4"]
    vals = {d: list(mf["decay"][d]["per_animal"].values()) for d in ds}
    dotplot(ax, ds, vals, "excess MI (bits)")
    ax.set_xlabel("separation between modules")
    ax.set_title("decays with\nseparation", pad=4)
    panel_label(ax, "A")

    ax = axes[1]
    keys = [("all", "all"), ("not_within_cassette", "non-\ncassette"),
            ("within_cassette", "within\ncassette"),
            ("not_within_abundance_matched", "non-cass.\nmatched")]
    vals = {lab: list(mf["cassette"][k]["per_animal"].values()) for k, lab in keys}
    dotplot(ax, [lab for _, lab in keys], vals, "excess MI (bits)")
    ax.set_title("survives removing\ngermline-linked pairs", pad=4)
    panel_label(ax, "B")

    ax = axes[2]
    c = controls.get("cassette_shuffled_null")
    if c:
        ax.bar([0], [c["null_mean"]], yerr=[c["null_sd"]], width=0.5,
               color=GREY, ecolor="black", capsize=3, label="shuffled cassettes")
        ax.bar([1], [c["real_observed_within_cassette_pairs"]], width=0.5,
               color=ORANGE, label="real cassettes")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["shuffled", "real"])
        ax.set_ylabel("observed pairs inside a cassette")
        ax.set_title(f"classification detects\nlinkage ({c['sd_above_null']:.1f} sd above null)",
                     pad=4)
        ax.text(0.02, -0.30, f"{c['replicates']} shuffles", transform=ax.transAxes,
                ha="left", fontsize=6, color=GREY)
    panel_label(ax, "C")

    fig.tight_layout(w_pad=2.0)
    save(fig, out_dir, "fig_dependence")


def fig_selection(proxy, controls, out_dir):
    """Fig: present in sequences that cannot have been selected as protein."""
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.9))

    ax = axes[0]
    if proxy:
        for i, key in enumerate(("productive", "stop_carrying")):
            ax.bar(i, proxy[key]["mean"], yerr=proxy[key]["se"], width=0.5,
                   color=[BLUE, ORANGE][i], ecolor="black", capsize=3)
            ax.text(i, proxy[key]["mean"] + proxy[key]["se"] + 0.08,
                    f"t={proxy[key]['mean']/proxy[key]['se']:.1f}", ha="center", fontsize=7)
            ax.text(i, 0.06, f"{proxy[key]['donors']} donors\n{proxy[key]['pairs']:,} pairs",
                    ha="center", va="bottom", fontsize=6, color="white")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["productive", "cannot fold"])
        ax.set_ylabel("excess MI (bits)")
        ax.axhline(0, color=GREY, lw=0.7, ls=":")
        ax.set_title("dependence without protein selection", pad=6)
    panel_label(ax, "A")

    ax = axes[1]
    cl = controls.get("clonality_by_arm")
    if cl:
        arms = ["productive", "stop_carrying"]
        ax.bar(range(2), [cl[a]["molecules_per_distinct"] for a in arms],
               width=0.5, color=[BLUE, ORANGE])
        ax.axhline(1.0, color=GREY, lw=0.7, ls=":")
        ax.set_xticks(range(2))
        ax.set_xticklabels(["productive", "cannot fold"])
        ax.set_ylabel("molecules per distinct sequence")
        ax.set_title(f"contrast is conservative\n({cl['inflation_ratio_productive_over_stop']:.2f}x more clonal)",
                     pad=6)
    panel_label(ax, "B")

    fig.tight_layout(w_pad=2.0)
    save(fig, out_dir, "fig_selection")


def fig_range(mf, collected, out_dir):
    """Fig: the dependence has a range of about one module, by two instruments."""
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.9))

    ax = axes[0]
    ds = [1, 2, 3, 4]
    means = [mf["decay"][f"d={d}"]["mean"] for d in ds]
    ses = [mf["decay"][f"d={d}"]["se"] for d in ds]
    ax.errorbar(ds, means, yerr=ses, marker="o", ms=4, color=BLUE,
                mfc="white", mew=1.0, capsize=2.5)
    ax.axhline(0, color=GREY, lw=0.7, ls=":")
    ax.set_xticks(ds)
    ax.set_xlabel("separation (modules)")
    ax.set_ylabel("excess MI (bits)")
    ax.set_title("model-free", pad=6)
    panel_label(ax, "A")

    ax = axes[1]
    ca = collected.get("context_ablation", {})
    order = ["window_1", "window_2", "window_3", "window_4", "unrestricted"]
    labs = ["1", "2", "3", "4", "all"]
    xs, ys, es = [], [], []
    for i, k in enumerate(order):
        if k in ca:
            xs.append(i)
            ys.append(ca[k]["delta_sym"])
            es.append(ca[k]["sd_seed"])
    ax.errorbar(xs, ys, yerr=es, marker="s", ms=4, color=VERM,
                mfc="white", mew=1.0, capsize=2.5, ls="none")
    if "unrestricted" in ca:
        ax.axhline(ca["unrestricted"]["delta_sym"], color=GREY, lw=0.7, ls="--")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs)
    ax.set_xlabel("modules of history visible")
    ax.set_ylabel(r"$\Delta$ (bits/molecule)")
    ax.set_title("model-side ablation", pad=6)
    panel_label(ax, "B")

    fig.tight_layout(w_pad=2.0)
    save(fig, out_dir, "fig_range")


def fig_calibration(collected, out_dir):
    """Fig: what the estimator reports when the truth is known or zero."""
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.9))

    ax = axes[0]
    floors = collected["artefact_floor"]
    labs, vals, errs = [], [], []
    for key, lab in (("dedup_3000steps_real3k", "3,000\nreal3k"),
                     ("dedup_3000steps_ladder3k", "3,000\nladder3k"),
                     ("dedup_6000steps", "6,000")):
        f = floors.get(key)
        if f and "mean" in f:
            labs.append(lab)
            vals.append(f["mean"])
            errs.append(f.get("se", 0))
    ax.errorbar(range(len(vals)), vals, yerr=errs, marker="o", ms=4, color=GREEN,
                mfc="white", mew=1.0, capsize=2.5, ls="none")
    ax.axhline(0, color=GREY, lw=0.7, ls=":")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs)
    ax.set_xlabel("synthetic corpus and training budget (steps)")
    ax.set_ylabel(r"$\Delta$ on a zero-dependence corpus")
    ax.set_title("artefact floor stays near zero", pad=6)
    panel_label(ax, "A")

    ax = axes[1]
    bs = collected["budget_sensitivity"]
    pts = [(3000, bs["steps_3000"]), (6000, bs["steps_6000"])]
    xs = [p[0] for p in pts if p[1]]
    ys = [p[1]["mean"] for p in pts if p[1]]
    es = [p[1].get("se", 0) for p in pts if p[1]]
    ax.errorbar(xs, ys, yerr=es, marker="D", ms=4, color=BLUE,
                mfc="white", mew=1.0, capsize=2.5)
    ax.set_xscale("log")
    ax.set_xticks([3000, 6000])
    ax.set_xticklabels(["3,000", "6,000"])
    ax.set_xlabel("training budget (steps)")
    ax.set_ylabel(r"$\Delta$ (bits/molecule)")
    ax.set_title("endpoint is budget-sensitive", pad=6)
    panel_label(ax, "B")

    fig.tight_layout(w_pad=2.0)
    save(fig, out_dir, "fig_calibration")


def fig_model(model, out_dir):
    """Fig: the model beats both baselines, and sampling from it reproduces the effect.

    Both panels are paired across folds, so they use connected lines rather than the
    dotplot the other figures use: the comparison is within fold, and six unconnected
    clouds would hide that every fold moves the same way.
    """
    folds = sorted(model["baselines"]["per_fold"])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))

    ax = axes[0]
    cols = ("independent_bits", "markov1_bits", "markov2_bits", "model_bits")
    per_fold = model["baselines"]["per_fold"]
    for j, f in enumerate(folds):
        v = [per_fold[f][c] for c in cols]
        ax.plot(range(len(cols)), v, "-", color=GREY, lw=0.6, zorder=2)
        ax.plot(range(len(cols)), v, ANIMAL_MARKERS[j], ms=3.4, color=BLUE,
                mfc="white", mew=0.8, zorder=3)
    for i, c in enumerate(cols):
        m = st.mean(per_fold[f][c] for f in folds)
        ax.hlines(m, i - 0.2, i + 0.2, color="black", lw=1.4, zorder=4)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["independent", "Markov-1", "Markov-2", "model"])
    ax.set_ylabel("held-out cross-entropy (bits/molecule)")
    ax.set_title("lower is better, 6 of 6 folds", pad=6)
    ax.text(0.5, 0.06, "one line per animal held out (n = 6)", transform=ax.transAxes,
            ha="center", fontsize=6.5, color=GREY)
    panel_label(ax, "A")

    ax = axes[1]
    g = model["generation"]
    cols = ("real", "generated", "shuffled_arm")
    for j, f in enumerate(folds):
        v = g["per_fold"][f]
        ax.plot(range(3), [v[c] for c in cols], "-", color=GREY, lw=0.6, zorder=2)
        ax.plot(range(3), [v[c] for c in cols], ANIMAL_MARKERS[j], ms=3.4, color=GREEN,
                mfc="white", mew=0.8, zorder=3)
    for i, c in enumerate(cols):
        ax.hlines(g[f"mean_{c}"], i - 0.2, i + 0.2, color="black", lw=1.4, zorder=4)
    ax.axhline(0, color=GREY, lw=0.7, ls=":", zorder=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["real\nheld-out", "generated", "shuffled-arm\ncontrol"])
    ax.set_ylabel("excess MI between adjacent modules (bits)")
    ax.set_title(f"generation recovers {g['recovery']:.0%} of it", pad=6)
    panel_label(ax, "B")

    fig.tight_layout(w_pad=2.4)
    save(fig, out_dir, "fig_model")


def main(a) -> int:
    def load(p):
        if not os.path.exists(p):
            return {}
        with open(p) as fh:
            return json.load(fh)

    mf = load(f"{a.workspace}/results_modelfree.json")
    collected = load(f"{a.workspace}/results_collected.json")
    controls = load(f"{a.workspace}/results_controls.json")
    model = load(f"{a.workspace}/results_model.json")
    proxy = load(a.proxy) if a.proxy else {}

    if model:
        fig_model(model, a.out)
    if mf.get("decay"):
        fig_dependence(mf, controls, a.out)
        fig_range(mf, collected, a.out)
    if proxy:
        fig_selection(proxy, controls, a.out)
    if collected.get("artefact_floor"):
        fig_calibration(collected, a.out)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", default="paper_workspace")
    p.add_argument("--proxy", help="proxy_result.json from the generation-proxy run")
    p.add_argument("--out", default="paper_workspace/figures")
    raise SystemExit(main(p.parse_args()))
