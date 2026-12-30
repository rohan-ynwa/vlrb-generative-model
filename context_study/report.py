"""Produce paired summaries only for a complete, aligned six-fold experiment."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .data import FOLDS, MAX_K, digest, save_json

PROTOCOL = Path(__file__).with_name("protocol.json")
KEYS = ("row", "j", "nt", "k", "terminal", "public", "truth")


def slices(keys):
    j = keys["j"]
    for group, keep in [("private", ~keys["public"]), ("all", np.ones(len(j), bool))]:
        for minimum in (2, 3, 4):
            yield group, f"j{minimum}plus", keep & (j >= minimum)
        for k in range(3, MAX_K + 1):
            yield group, f"k{k}_j3plus", keep & (j >= 3) & (keys["k"] == k)
        for end in (True, False):
            yield (
                group,
                ("terminal" if end else "internal") + "_j3plus",
                keep & (j >= 3) & (keys["terminal"] == end),
            )


def summarize(values):
    animals = list(values)
    fold = np.array([np.mean(values[a]) for a in animals])
    return {
        "animal_means": dict(zip(animals, fold)),
        "paired_seeds": values,
        "mean": fold.mean(),
        "positive": int((fold > 0).sum()),
        "animal_sd": fold.std(ddof=1) if len(fold) > 1 else None,
        "within_fold_seed_sd": {a: np.std(values[a], ddof=1) for a in animals},
        "leave_out": {a: np.delete(fold, i).mean() for i, a in enumerate(animals)}
        if len(fold) > 1
        else {},
    }


def read_seed(path, ref, meta, seed, config):
    settings = json.loads((path / "complete.json").read_text())
    if (
        settings["mode"] != "study"
        or not settings["outer_test_scored"]
        or settings["protocol"] != digest(PROTOCOL)
        or settings["config"] != config
        or settings["seed"] != seed
        or settings["actual_optimizer"] != config["optimizer"]
        or any(
            settings["source"].get(k) != meta[k]
            for k in ["fold", "corpus_sha256", "vocabulary_sha256"]
        )
    ):
        raise ValueError(f"Unmatched run {path}")
    if digest(path / "targets.npz") != settings["targets_sha256"]:
        raise ValueError("Corrupt keys")
    with np.load(path / "targets.npz") as keys:
        for k in KEYS:
            np.testing.assert_array_equal(ref[k], keys[k], err_msg=k)
    losses = {}
    for arm in config["arms"]:
        file = path / f"{arm}.npy"
        a = settings["arms"][arm]
        if (
            a["arm"] != arm
            or digest(file) != a["scores_sha256"]
            or a["history"][-1]["step"] != config["optimizer"]["steps"]
        ):
            raise ValueError(f"Unmatched scores {file}")
        v = np.load(file)
        if v.shape != ref["j"].shape or not np.isfinite(v).all():
            raise ValueError("Invalid losses")
        losses[arm] = v
    return losses, settings["environment"]["code"]


def collect(root, counts):
    config = json.loads(PROTOCOL.read_text())
    manifest = json.loads((counts / "manifest.json").read_text())
    if manifest["protocol"] != digest(PROTOCOL):
        raise ValueError("Protocol mismatch")
    groups = {}
    code = None
    for fold in FOLDS:
        path = counts / f"{fold}.npz"
        meta = manifest["folds"][fold]
        if digest(path) != meta["table_sha256"]:
            raise ValueError("Counts changed")
        with np.load(path) as file:
            ref = {key: file[key] for key in file.files}
        seeds = []
        for seed in config["seeds"]:
            loss, src = read_seed(
                root / f"study-{fold}-{seed}", ref, meta, seed, config
            )
            if code is not None and src != code:
                raise ValueError("Mixed study code")
            code = src
            seeds.append(loss)
        for group, name, mask in slices(ref):
            if not mask.any():
                continue
            row = groups.setdefault(
                f"{group}/{name}", {"targets": {}, "loss": {}, "gain": {}}
            )
            row["targets"][fold] = int(mask.sum())
            scores = {
                arm: [s[arm][mask].mean() for s in seeds] for arm in config["arms"]
            }
            for baseline in ("layout_pos_prev", "prev2", "prev3"):
                b = ref[baseline + ("_all" if group == "all" else "")][mask]
                if np.isfinite(b).all():
                    scores[baseline] = [b.mean()] * len(seeds)
            for arm, vals in scores.items():
                row["loss"].setdefault(arm, {})[fold] = float(np.mean(vals))
            for left, right in [
                ("T0", "T1"),
                ("T1", "Tfull"),
                ("layout_pos_prev", "Tfull"),
                ("prev2", "Tfull"),
                ("prev3", "Tfull"),
            ]:
                if left in scores and right in scores:
                    row["gain"].setdefault(left + "-" + right, {})[fold] = (
                        np.array(scores[left]) - scores[right]
                    ).tolist()
    for group in groups.values():
        group["gain"] = {k: summarize(v) for k, v in group["gain"].items()}
        group["loss_mean"] = {
            arm: np.mean(list(v.values())) for arm, v in group["loss"].items()
        }
    for j, n in config["expected_private_targets"].items():
        if sum(groups[f"private/j{j}plus"]["targets"].values()) != n:
            raise ValueError("Changed target count")
    gain = groups["private/j3plus"]["gain"]["T1-Tfull"]
    threshold = -math.log2(1 - config["practical_perplexity_reduction"])
    return {
        "threshold_bits": threshold,
        "code": code,
        "protocol": digest(PROTOCOL),
        "flag": bool(
            gain["mean"] > threshold
            and gain["positive"] >= 5
            and min(gain["leave_out"].values()) > 0
        ),
        "primary": gain,
        "groups": groups,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--counts", type=Path, default=Path("work/context_v1/counts"))
    a = p.parse_args()
    save_json(a.root / "paired.json", collect(a.root, a.counts))
