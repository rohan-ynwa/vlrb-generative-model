"""Post hoc covariate standardization of the PF00560 agreement sensitivity."""

import numpy as np

from .data import FOLDS, load, save_json
from .pfam_check import OUT, STUDY, annotate, recover, row_ids, summarize
from .prefix_check import known_prefix


def contrast(flags):
    out = {}
    for fold in FOLDS:
        data, train, _ = load(fold)
        keys = data.keys(~train, train)
        core = (keys["j"] >= 3) & ~keys["public"]
        k, j, nt, row = (keys[key][core] for key in ("k", "j", "nt", "row"))
        seen = known_prefix(data, train, keys)[core]
        paths = [STUDY / f"study-{fold}-{seed}" for seed in range(3)]
        val = np.mean(
            [
                np.load(path / "T1.npy")[core] - np.load(path / "Tfull.npy")[core]
                for path in paths
            ],
            axis=0,
        )
        for label, index in (("within_one", 2), ("exact", 3)):
            agree = np.array([flags[fold][int(r)][index] for r in row])
            pairs = []
            # Compare only in shared strata, weighting both groups as the agreement subset.
            code = ((k * 16 + j) * 2 + nt) * 2 + seen
            for tag in np.unique(code):
                a = val[(code == tag) & agree]
                b = val[(code == tag) & ~agree]
                if len(a) and len(b):
                    pairs.append([len(a), len(b), a.mean(), b.mean()])
            na, nb, a, b = np.array(pairs).T
            out.setdefault(label, {})[fold] = {
                "agree_n": int(na.sum()),
                "other_n": int(nb.sum()),
                "agree_gain": float(np.average(a, weights=na)),
                "other_standardized": float(np.average(b, weights=na)),
                "gap": float(np.average(a - b, weights=na)),
                "seen_share": float(seen[agree].mean()),
                "other_seen_share": float(seen[~agree].mean()),
                "strata": len(pairs),
            }
    return out


def export_membership(flags):
    """Keep only aligned row indices and flags, so checks need no further raw reads."""
    arrays = {}
    for fold in FOLDS:
        rows = sorted(flags[fold])
        if not rows or rows[0] < 0:
            raise ValueError(f"Invalid membership rows for {fold}")
        arrays[fold + "_row"] = np.asarray(rows, dtype=np.int32)
        arrays[fold + "_near"] = np.asarray(
            [flags[fold][r][2] for r in rows], dtype=bool
        )
        arrays[fold + "_exact"] = np.asarray(
            [flags[fold][r][3] for r in rows], dtype=bool
        )
        assert not (arrays[fold + "_exact"] & ~arrays[fold + "_near"]).any()
    np.savez_compressed(OUT / "membership.npz", **arrays)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    wanted = {}
    for f in FOLDS:
        wanted.update(row_ids(f))
    found = recover(wanted)
    flags, offsets = annotate(wanted, found)
    export_membership(flags)
    summarize(flags, offsets)
    save_json(OUT / "mix.json", contrast(flags))
