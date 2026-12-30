"""Replay per-target loss comparisons on CPU using only NumPy."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FOLDS = ("ATAAAT", "ATACAT", "ATAGAT", "ATATAT", "ATTAAT", "ATTTAT")
T = ("T0", "T1", "Tfull")
C = ("C0", "C1", "C2", "Cfull")
E = ("pre_one", "pre_full", "random_one", "random_full")


def read(path):
    return json.loads((ROOT / path).read_text())


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=False)


def load(fold, changed=False):
    path = ROOT / "scores" / (fold + ("_75" if changed else "") + ".npz")
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    n = len(data["j"])
    if not (np.all(data["j"] >= 3) and np.all(data["j"] <= data["k"])):
        raise ValueError(f"Invalid target positions in {path}")
    for arm in T + C + (() if changed else E):
        values = data[arm]
        if values.shape != (1 if arm in C else 3, n) or not np.isfinite(values).all():
            raise ValueError(f"Invalid losses for {arm} in {path}")
    np.testing.assert_array_equal(data["terminal"], data["j"] == data["k"])
    if (data["public"] & ~data["seen"]).any():
        raise ValueError("A shared row cannot have a new prefix")
    return data


def masks(d):
    private = ~d["public"]
    return {
        "primary": private,
        "private_seen": private & d["seen"],
        "private_new": private & ~d["seen"],
        "shared": d["public"],
        "all": np.ones_like(private),
        "j4": private & (d["j"] >= 4),
        "k4": private & (d["k"] == 4),
        "internal": private & ~d["terminal"],
        "terminal": private & d["terminal"],
    }


def losses(d, mask, arms):
    return {arm: d[arm][:, mask].mean(axis=1) for arm in arms}


def gains(row):
    return {
        a + "-" + b: row[a] - row[b]
        for a, b in [
            ("T0", "T1"),
            ("T1", "Tfull"),
            ("C0", "C1"),
            ("C1", "Cfull"),
            ("C1", "C2"),
            ("C1", "T1"),
            ("Cfull", "T1"),
        ]
    }


def describe(values):
    # The rows are held-out animals. Columns are matched seeds.
    animals = np.mean(values, axis=1)
    seeds = np.mean(values, axis=0)
    omit = (animals.sum() - animals) / (len(animals) - 1)
    sd = f"{np.std(seeds, ddof=1):.6f}" if len(seeds) > 1 else "  fixed "
    return (
        f"{animals.mean():+.7f}   {sd}   {np.std(animals, ddof=1):.6f}   "
        f"{sum(animals > 0)}/6   [{omit.min():+.6f}, {omit.max():+.6f}]"
    )


def compare_predictors(records, common, paired, counts, sensitivity):
    """Post hoc contrasts for private targets, one fixed count fit per fold."""
    print("Post hoc comparison. Positive differences favour T1 (bits per target).")
    print("Held out     Cfull - T1 (seeds 0, 1, 2)      C1 - T1 (seeds 0, 1, 2)")
    gaps = {}
    for key in ("Cfull-T1", "C1-T1"):
        gaps[key] = np.stack([records[f][key] for f in FOLDS])
    for i, fold in enumerate(FOLDS):
        if common:
            ref = sensitivity["primary"]["folds"][fold]["loss"]
            t1 = np.array(ref["T1"])
        else:
            # Recover original T1 per seed from two independently saved contrasts
            # against a deterministic reference and check the seed order.
            other = paired["gain"]["layout_pos_prev-Tfull"]["paired_seeds"][fold]
            history = paired["gain"]["T1-Tfull"]["paired_seeds"][fold]
            t1 = paired["loss"]["layout_pos_prev"][fold] - np.array(other) + history
            ref = {arm: counts["private/j3plus"]["loss"][arm][fold] for arm in C}
        for arm in ("Cfull", "C1"):
            check(gaps[arm + "-T1"][i], np.asarray(ref[arm]) - t1)
        print(
            f"{fold:9}",
            "     ".join(" ".join(f"{x:+.7f}" for x in g[i]) for g in gaps.values()),
        )
    for key, matrix in gaps.items():
        check(matrix.shape, (6, 3))
        # The two threshold analyses share five folds. Never pool them.
        print(f"  {key:16}", describe(matrix))
        print(
            f"  T1 lower at every seed for {(matrix > 0).all(axis=1).sum()}/{len(matrix)} animals, "
            f"range [{matrix.min():+.7f}, {matrix.max():+.7f}], "
            f"perplexity reduction {100 * (1 - 2 ** (-matrix.mean())):.3f}%"
        )
        check((matrix > 0).sum(), 18)
    check(
        gaps["Cfull-T1"].mean(), 0.2370422681226804 if common else 0.21365475361129752
    )
    check(gaps["C1-T1"].mean(), 0.23901723202315903 if common else 0.2150038521374357)


def replay(study, common):
    paired = read("local/paired.json")["groups"]["private/j3plus"]
    prefix = read("local/prefix.json")["groups"]
    counts = read("local/matched_counts.json")["groups"]
    sensitivity = read("local/common75.json")["groups"]
    for group in sensitivity:
        records = {}
        n = 0
        for fold, d in study.items():
            mask = masks(d)[group]
            n += int(mask.sum())
            row = losses(d, mask, T + C)
            records[fold] = gains(row)
            if common:
                ref = sensitivity[group]["folds"][fold]
                check(mask.sum(), ref["n"])
                for arm, v in row.items():
                    check(v, ref["loss"][arm])
                continue
            if group == "primary":
                check(mask.sum(), paired["targets"][fold])
                for arm in T:
                    check(row[arm].mean(), paired["loss"][arm][fold])
                for key in ("T0-T1", "T1-Tfull"):
                    check(records[fold][key], paired["gain"][key]["paired_seeds"][fold])
            name = "private" if group == "primary" else group
            if name in prefix:
                check(mask.sum(), prefix[name]["n"][fold])
                for key in ("T0-T1", "T1-Tfull"):
                    check(
                        records[fold][key],
                        prefix[name]["gain"][key]["paired_seeds"][fold],
                    )
            label = {
                "primary": "private/j3plus",
                "shared": "shared",
                "j4": "private/j4plus",
                "k4": "private/k4_j3plus",
            }.get(group)
            if label:
                for arm in C:
                    check(row[arm][0], counts[label]["loss"][arm][fold])
        if common:
            check(n, sensitivity[group]["n"])
        if group in ("primary", "shared", "private_new", "private_seen", "all"):
            print("75%" if common else "Original", group, n)
            if group == "primary":
                compare_predictors(records, common, paired, counts, sensitivity)
                print("Within-model gains from additional history")
            for key in ("T0-T1", "T1-Tfull", "C0-C1", "C1-Cfull"):
                matrix = np.stack([records[f][key] for f in FOLDS])
                if common:
                    check(matrix.mean(), sensitivity[group]["gain"][key]["mean"])
                print(f"  {key:16}", describe(matrix))


def matched(old, new):
    ref = read("local/common75.json")["intersection"]
    for label, d in [("original", old), ("common", new)]:
        mask = d["matched"]
        if (mask & d["public"]).any():
            raise ValueError("Shared target in matched cohort")
        row = losses(d, mask, T + C)
        expected = ref["same_read_" + label]
        check(mask.sum(), expected["n"])
        for arm, v in row.items():
            check(v, expected["loss"][arm])
        print(
            "Matched ATAGAT",
            label,
            mask.sum(),
            "T1-Tfull",
            gains(row)["T1-Tfull"].mean(),
        )


def annotation(study):
    ref = read("local/pfam_position.json")["groups"]
    for group, summary in ref.items():
        definition, position = group.split("/")
        values = []
        for fold, d in study.items():
            mask = ~d["public"] & d[definition]
            if position != "all":
                mask &= masks(d)[position]
            check(mask.sum(), summary["n"][fold])
            row = losses(d, mask, T)
            for metric, a, b in (("history", "T1", "Tfull"), ("adjacent", "T0", "T1")):
                check(row[a] - row[b], summary["gain"][metric]["paired_seeds"][fold])
            values.append(row["T1"] - row["Tfull"])
        print(f"  {group:16}", describe(np.stack(values)))


def esm(study):
    ref = read("../esm_followup/paired_repeats.json")
    for name, group in ref["groups"].items():
        rows = []
        total = 0
        for d in study.values():
            mask = masks(d)[
                {"seen": "private_seen", "new": "private_new"}.get(name, name)
            ]
            total += int(mask.sum())
            row = losses(d, mask, E)
            row["history_pre"] = row["pre_one"] - row["pre_full"]
            row["history_random"] = row["random_one"] - row["random_full"]
            row["interaction"] = row["history_pre"] - row["history_random"]
            for h in ("one", "full"):
                row["transfer_" + h] = row["random_" + h] - row["pre_" + h]
            rows.append(row)
        check(total, group["targets"])
        for key in rows[0]:
            matrix = np.stack([a[key] for a in rows])
            expected = group[key]
            check(matrix.mean(axis=1), [expected["animals"][f] for f in FOLDS])
            check(
                matrix.mean(axis=0),
                [expected["seed_means"][str(s)] for s in ref["seeds"]],
            )
            check(matrix.mean(axis=0).std(ddof=1), expected["seed_sd"])
            check(matrix.mean(), expected["mean"])
            if name == "primary" and key not in E:
                print(f"  {key:16}", describe(matrix))


if __name__ == "__main__":
    original = {f: load(f) for f in FOLDS}
    updated = dict(original, ATAGAT=load("ATAGAT", True))
    print(
        "Contrast           Mean (bits)   Seed SD    Animal SD   Positive   Omit-one range"
    )
    replay(original, False)
    replay(updated, True)
    matched(original["ATAGAT"], updated["ATAGAT"])
    print("Boundary agreement, T1-Tfull")
    annotation(original)
    print("ESM-2, original private targets")
    esm(original)
    print("Score replay passed.")
