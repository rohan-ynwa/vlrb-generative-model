#!/usr/bin/env python3
"""Collect the per-fold model, baseline and generation numbers behind Fig 1.

Baselines come from results/n6/ and work/vocab6/, with each count arm at the alpha chosen
for it on a validation split; the alpha=1 value is kept alongside because the manuscript
reports it as a sensitivity. The generation columns are read from score_generated.py's
output.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st



def baselines(root: str, tuned_path: str) -> dict:
    """Per-fold comparator and model bits. Count arms are at their tuned alpha."""
    tuned = json.load(open(tuned_path))["per_fold"]
    per = {}
    for path in sorted(glob.glob(f"{root}/work/vocab6/markov.*.json")):
        mk = json.load(open(path))
        fold = mk["fold"]
        t = tuned[fold]
        seeds = sorted(glob.glob(f"{root}/results/n6/fold_{fold}/fold_{fold}_seed*.json"))
        model = st.mean(json.load(open(p))["real"]["h_raw_bits"] for p in seeds)
        per[fold] = {"model_bits": model,
                     "markov1_bits": t["markov1_tuned"],
                     "markov1_bits_alpha_1": mk["markov1_bits_per_molecule"],
                     "alpha_markov1": t["alpha_markov1"],
                     "markov2_bits": t["markov2_tuned"],
                     "independent_bits": t["independent_tuned"],
                     "seeds": len(seeds),
                     "test_molecules": mk["test_molecules"]}
    return per


def summarise(per: dict) -> dict:
    gain_mk = [v["markov1_bits"] - v["model_bits"] for v in per.values()]
    gain_ind = [v["independent_bits"] - v["model_bits"] for v in per.values()]
    return {"per_fold": per,
            "mean_model_bits": st.mean(v["model_bits"] for v in per.values()),
            "mean_markov1_bits": st.mean(v["markov1_bits"] for v in per.values()),
            "mean_markov2_bits": st.mean(v["markov2_bits"] for v in per.values()),
            "markov2_worse_than_markov1_folds": sum(v["markov2_bits"] > v["markov1_bits"]
                                                    for v in per.values()),
            "mean_independent_bits": st.mean(v["independent_bits"] for v in per.values()),
            "gain_over_markov1": {"mean": st.mean(gain_mk), "sd": st.stdev(gain_mk),
                                  "folds_positive": sum(g > 0 for g in gain_mk)},
            "gain_over_independent": {"mean": st.mean(gain_ind), "sd": st.stdev(gain_ind),
                                      "folds_positive": sum(g > 0 for g in gain_ind)}}



def main(a) -> int:
    out = {"baselines": summarise(baselines(a.root, a.tuned)),
           "generation": json.load(open(a.generation))}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    b = out["baselines"]
    print(f"model {b['mean_model_bits']:.3f}  markov1 {b['mean_markov1_bits']:.3f}  "
          f"markov2 {b['mean_markov2_bits']:.3f}  "
          f"independent {b['mean_independent_bits']:.3f} bits/molecule")
    print(f"  second order worse than first in "
          f"{b['markov2_worse_than_markov1_folds']}/6 folds")
    for k in ("gain_over_markov1", "gain_over_independent"):
        g = b[k]
        print(f"  {k:24} {g['mean']:+.3f}  sd {g['sd']:.3f}  {g['folds_positive']}/6")
    g = out["generation"]
    print(f"generation: real {g['mean_real']:+.4f}  generated {g['mean_generated']:+.4f}  "
          f"shuffled arm {g['mean_shuffled_arm']:+.4f}  recovery {g['recovery']:.0%}  "
          f"{g['folds_generated_positive']}/6")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".")
    p.add_argument("--tuned", default="paper_workspace/results_markov_tuned.json")
    p.add_argument("--generation", default="paper_workspace/results_generation.json",
                   help="output of score_generated.py")
    p.add_argument("--out", default="paper_workspace/results_model.json")
    raise SystemExit(main(p.parse_args()))
