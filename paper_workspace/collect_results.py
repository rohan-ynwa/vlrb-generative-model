#!/usr/bin/env python3
"""Collect every number the manuscript cites into one auditable file.

Each entry records the quantity, its value, and the directory it came from, so a figure
caption or a sentence in the Results can be traced to the files that produced it. Nothing
here recomputes anything from the corpora; it reads what the runs wrote.

The model-free estimates are not in this file because they are computed from the corpora
rather than from run outputs; `modelfree_results.py` produces those.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics as st

NB = 1.48  # Nadeau-Bengio correction on the cross-fold SE; an analysis choice, not registered


def cells(path: str):
    """Every per-cell result JSON under a run directory."""
    return [json.load(open(f)) for f in sorted(glob.glob(f"{path}/fold_*.json"))]


def by_fold(path: str):
    """Fold means, so the unit of inference is the animal and seeds are averaged within it."""
    per = collections.defaultdict(list)
    for d in cells(path):
        per[d["fold"]].append(d["delta_dep_sym"])
    return {f: st.mean(v) for f, v in per.items()}


def summarise(path: str) -> dict:
    folds = by_fold(path)
    if not folds:
        return {}
    vals = list(folds.values())
    out = {"n_folds": len(vals), "mean": st.mean(vals), "per_fold": folds,
           "n_cells": len(cells(path))}
    if len(vals) > 1:
        out["sd"] = st.stdev(vals)
        out["se"] = st.stdev(vals) / len(vals) ** 0.5
        out["se_nb"] = out["se"] * NB
        out["t"] = out["mean"] / out["se_nb"]
        out["folds_positive"] = sum(1 for v in vals if v > 0)
    return out


def per_slot(path: str) -> dict:
    """Mean per-slot (shuffled minus real) across cells. Sums to delta_dep_raw, not sym."""
    acc = collections.defaultdict(list)
    for d in cells(path):
        real, shuf = d["real"]["per_slot_bits"], d["shuffled"]["per_slot_bits"]
        for slot in real:
            acc[slot].append(shuf[slot] - real[slot])
    return {s: st.mean(v) for s, v in acc.items()}


def main(a) -> int:
    R = a.results
    out = {"nadeau_bengio_factor": NB,
           "note": "se_nb is the cross-fold SE times 1.48; this correction is an analysis "
                   "choice and is not part of the registered design"}

    # n6 keeps one directory per fold, so collect them individually
    folds = {}
    for d in sorted(glob.glob(f"{R}/n6/fold_*")):
        fold = os.path.basename(d).replace("fold_", "")
        s = summarise(d)
        if s:
            folds[fold] = {"mean": s["mean"], "sd_seed": st.stdev(
                [c["delta_dep_sym"] for c in cells(d)]) if s["n_cells"] > 1 else 0.0,
                "n_seeds": s["n_cells"]}
    if folds:
        vals = [v["mean"] for v in folds.values()]
        out["fitted_endpoint_n6"] = {
            "per_fold": folds, "n_folds": len(vals), "mean": st.mean(vals),
            "sd": st.stdev(vals), "se": st.stdev(vals) / len(vals) ** 0.5,
            "folds_positive": sum(1 for v in vals if v > 0),
            "source": f"{R}/n6/", "budget_steps": 3000,
            "vocabulary": "per-fold, clustered on that fold's five training animals only"}
        out["fitted_endpoint_n6"]["t"] = out["fitted_endpoint_n6"]["mean"] / out["fitted_endpoint_n6"]["se"]

    out["artefact_floor"] = {
        "dedup_300steps": summarise(f"{R}/real300/floor_synth.base") or None,
        "dedup_3000steps_real3k": summarise(f"{R}/real3k/floor_synth.base") or None,
        "dedup_3000steps_ladder3k": summarise(f"{R}/ladder3k/tok.synth.base") or None,
        "dedup_6000steps": summarise(f"{R}/three/C_6000_floor") or None,
        "clone_replicated_3000steps": summarise(f"{R}/clonenull/clone_null") or None,
        "note": "true dependence is zero by construction in every row; the two "
                "dedup_3000steps rows are different synthetic corpora at one budget",
    }

    out["budget_sensitivity"] = {
        "steps_300": summarise(f"{R}/real300/real_ATAGAT") or None,
        "steps_3000": summarise(f"{R}/real3k/real_ATAGAT") or None,
        "steps_6000": summarise(f"{R}/three/C_6000") or None,
        "note": "same fold, same corpus, same estimator; only the training budget differs",
    }

    out["length_neutralised"] = {
        "unstratified": summarise(f"{R}/real3k/real_ATAGAT") or None,
        "length_stratified": summarise(f"{R}/three/A_len_neutral") or None,
        "per_slot_unstratified": per_slot(f"{R}/real3k/real_ATAGAT"),
        "per_slot_stratified": per_slot(f"{R}/three/A_len_neutral"),
        "note": "LRR-CT permuted only within its own amino-acid length class",
    }

    out["attribution_3000steps"] = {
        slot: {"delta_sym": summarise(f"{R}/three/B_only_{slot}")["mean"],
               "per_slot": per_slot(f"{R}/three/B_only_{slot}")}
        for slot in ("CP", "LRR-CT", "LRRv")
        if summarise(f"{R}/three/B_only_{slot}")
    }

    out["context_ablation"] = {}
    for d in sorted(glob.glob(f"{R}/range/range_w*")):
        w = int(d.split("_w")[-1])
        s = summarise(d)
        if s:
            out["context_ablation"][("unrestricted" if w == 0 else f"window_{w}")] = {
                "delta_sym": s["mean"],
                "sd_seed": st.stdev([c["delta_dep_sym"] for c in cells(d)]),
                "h_raw": st.mean(c["real"]["h_raw_bits"] for c in cells(d))}

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: vv for kk, vv in list(v.items())[:3]})
                      for k, v in out.items()}, indent=1, default=str)[:2000])
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results", help="the results/ directory")
    p.add_argument("--out", default="paper_workspace/results_collected.json")
    raise SystemExit(main(p.parse_args()))
