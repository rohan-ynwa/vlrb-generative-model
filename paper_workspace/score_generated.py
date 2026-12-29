#!/usr/bin/env python3
"""Score generated repertoires with the model-free estimator, for Fig 1B.

This is the out-of-sample validation. For each fold the model was fitted to five animals
and sampled a repertoire the size of the sixth; the quantity scored here never entered the
training loss and the held-out animal never entered training. The shuffled arm was fitted
to a corpus with co-occurrence destroyed, so its generated repertoire is the two-sided
control and should score near zero.

The estimator is the one in modelfree_results.py, unchanged: plug-in mutual information
between adjacent LRRv tokens minus a within-layout permutation null, stratified by layout
and pair-weighted.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st

from modelfree_results import adjacent_excess, load_lrrv

FOLDS = ["ATAAAT", "ATACAT", "ATAGAT", "ATATAT", "ATTAAT", "ATTTAT"]


def excess_of(tokens_tsv: str, animal: str | None = None) -> float:
    if not os.path.exists(tokens_tsv) and os.path.exists(tokens_tsv + ".gz"):
        tokens_tsv += ".gz"      # archived repertoires ship compressed
    mol, owner = load_lrrv(tokens_tsv)
    if animal is not None:
        mol = {k: v for k, v in mol.items() if owner[k] == animal}
        owner = {k: animal for k in mol}
    per = adjacent_excess(mol, owner, 1)
    return st.mean(per.values())


def main(a) -> int:
    per = {}
    for fold in FOLDS:
        gen_dir = os.path.join(a.generated, f"gen_{fold}")
        per[fold] = {
            "real": excess_of(os.path.join(a.corpora, f"corpus.{fold}.tsv"), fold),
            "generated": excess_of(os.path.join(gen_dir, "generated_real.tsv")),
            "shuffled_arm": excess_of(os.path.join(gen_dir, "generated_shuffled.tsv")),
            "molecules": json.load(open(os.path.join(gen_dir, "generated_real.json")))
                             ["molecules_generated"],
        }
        r = per[fold]
        print(f"  {fold}  real {r['real']:+.4f}  generated {r['generated']:+.4f}  "
              f"shuffled {r['shuffled_arm']:+.4f}  n {r['molecules']:,}")

    means = {k: st.mean(per[f][k] for f in FOLDS)
             for k in ("real", "generated", "shuffled_arm")}
    out = {"per_fold": per,
           "mean_real": means["real"], "mean_generated": means["generated"],
           "mean_shuffled_arm": means["shuffled_arm"],
           "recovery": means["generated"] / means["real"],
           "folds_generated_positive": sum(per[f]["generated"] > 0 for f in FOLDS),
           "source": a.generated}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nmean real {means['real']:+.4f}  generated {means['generated']:+.4f}  "
          f"shuffled arm {means['shuffled_arm']:+.4f}  "
          f"recovery {out['recovery']:.0%}  {out['folds_generated_positive']}/6")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generated", default="results/gen_tsv")
    p.add_argument("--corpora", default="work/vocab6")
    p.add_argument("--out", default="paper_workspace/results_generation.json")
    raise SystemExit(main(p.parse_args()))
