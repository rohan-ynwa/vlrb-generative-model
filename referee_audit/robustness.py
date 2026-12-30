import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from context_study.data import FOLDS
from vlrtools.corpus import load_corpus

from .association import join_edges, pooled


def metrics(groups, nt=99):
    accum = defaultdict(list)
    for k in [2, 3, 4, 5, 6]:
        mats = [t for t in groups if t.shape[1] == k]
        if not mats:
            continue
        z = np.concatenate(mats)
        ds = [d for d in range(1, min(k, 4)) if len(z) * (k - d) >= 200]
        if not ds:
            continue
        obs = {d: pooled(z, d) for d in ds}
        samples = defaultdict(list)
        for _ in range(nt):
            null = np.concatenate([rng.permuted(t, axis=0) for t in mats])
            mark = np.concatenate([join_edges(t, rng) for t in mats]) if k >= 3 else z
            for d in ds:
                samples[d].append([obs[d] - pooled(null, d), obs[d] - pooled(mark, d)])
        for d in ds:
            accum[d].append([k, len(z) * (k - d), *np.mean(samples[d], axis=0)])
    return accum


rng = np.random.default_rng(1314)
if __name__ == "__main__":
    results = {a: {} for a in FOLDS}
    # The global check consumed the first draws of the original random stream.
    for mode in ["global", "fold"]:
        for a in FOLDS:
            if mode == "fold" or a == FOLDS[0]:
                c = load_corpus(
                    "work/tok.real.dd.nosub.tsv"
                    if mode == "global"
                    else f"work/vocab6/corpus.{a}.tsv"
                )
            sub = c.subset([a])
            oov = c.n_tokens - 1
            mats = []
            kept = []
            for layout, g in sub.groups.items():
                z = g["tokens"][:, np.array(layout) == c.slot_index["LRRv"]]
                mats.append(z)
                h = z[(z != oov).all(1)]
                if len(h):
                    kept.append(h)
            results[a][mode] = {
                "oov": int(sum((z == oov).sum() for z in mats)),
                "all": int(sum(z.size for z in mats)),
                "drop": int(sum(len(z) for z in mats) - sum(len(z) for z in kept)),
                "clean": metrics(kept),
            }
            if mode == "fold":
                results[a][mode]["unfiltered"] = metrics(mats)
            print(a, mode, results[a][mode]["oov"], flush=True)
            Path(__file__).with_name("robustness.json").write_text(
                json.dumps(results, indent=1)
            )
