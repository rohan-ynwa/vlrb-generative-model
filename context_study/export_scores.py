"""Export scores from verified training bundles. No read identifiers or labels."""

import argparse
from pathlib import Path

import numpy as np

from .data import FOLDS


def export(original, common, esm, dest, membership):
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(common / "paired_rows.npz") as archive:
        pairs = archive["pairs"]
        original_counts = {k: archive[k] for k in ("C0", "C1", "C2", "Cfull")}
    for fold, changed in [(f, False) for f in FOLDS] + [("ATAGAT", True)]:
        root = common / "out" if changed else original
        runs = [root / f"study-{fold}-{s}" for s in range(3)]
        keys = dict(np.load(runs[0] / "targets.npz"))
        eligible = keys["j"] >= 3
        scores = {k: keys[k] for k in ("j", "k", "public", "terminal")}
        for run in runs[1:]:
            with np.load(run / "targets.npz") as other:
                for k, v in keys.items():
                    np.testing.assert_array_equal(v, other[k])
        for name in ("T0", "T1", "Tfull"):
            scores[name] = np.stack([np.load(run / (name + ".npy")) for run in runs])
        counts = dict(np.load(common / f"counts-{fold}.npz"))
        if not changed:
            runs_esm = [
                dict(np.load(esm / f"esm{s}" / f"{fold}.npz")) for s in (41, 42, 43)
            ]
            for table in runs_esm:
                for k, v in keys.items():
                    np.testing.assert_array_equal(v, table[k])
                np.testing.assert_array_equal(table["seen"], runs_esm[0]["seen"])
            for name in ("pre_one", "pre_full", "random_one", "random_full"):
                scores[name] = np.stack([a[name] for a in runs_esm])
            if fold == "ATAGAT":
                counts = dict(original_counts, seen=runs_esm[0]["seen"])
            else:
                np.testing.assert_array_equal(
                    counts["seen"][eligible], runs_esm[0]["seen"][eligible]
                )
        scores["seen"] = counts["seen"]
        for name in ("C0", "C1", "C2", "Cfull"):
            scores[name] = counts[name][None, :]
        if fold == "ATAGAT":
            matched = np.zeros_like(eligible)
            matched[pairs[:, int(changed)]] = True
            if matched.sum() != len(pairs) or np.any(
                matched & (~eligible | keys["public"])
            ):
                raise ValueError("Invalid common-cohort membership")
            scores["matched"] = matched
        reduced = {k: v[..., eligible] for k, v in scores.items()}
        if not changed:
            with np.load(membership) as flags:
                rows = flags[fold + "_row"]
                idx = keys["row"][eligible]
                np.testing.assert_array_equal(rows, np.unique(idx))
                for label in ("near", "exact"):
                    reduced[label] = flags[fold + "_" + label][
                        np.searchsorted(rows, idx)
                    ]
        if not all(np.isfinite(v).all() for v in reduced.values()):
            raise ValueError("Unexpected nonfinite score")
        filename = fold + ("_75" if changed else "") + ".npz"
        np.savez_compressed(dest / filename, **reduced)
        print(filename, eligible.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("--common", type=Path, default=Path("work/common75"))
    p.add_argument("--esm", type=Path, default=Path("work/followup"))
    p.add_argument(
        "--membership",
        type=Path,
        default=Path("work/followup/positionresults/membership.npz"),
    )
    p.add_argument("--dest", type=Path, default=Path("context_study/scores"))
    export(**vars(p.parse_args()))
