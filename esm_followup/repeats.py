"""Combine the three paired ESM runs, separating seed variation from animal variation."""

import argparse
import json
from pathlib import Path

import numpy as np

from context_study.data import FOLDS, digest, save_json

from .collect import HERE, summary

PLAN = json.loads((HERE / "repeat_plan.json").read_text())


def paired(values):
    if values.shape != (len(PLAN["seeds"]), len(FOLDS)):
        raise ValueError("Expected three seed rows and six animal columns")
    seeds = values.mean(axis=1)
    animals = values.mean(axis=0)
    return {
        "mean": float(seeds.mean()),
        "seed_means": dict(zip(map(str, PLAN["seeds"]), seeds.tolist())),
        "seed_sd": float(seeds.std(ddof=1)),
        "animals": dict(zip(FOLDS, animals.tolist())),
        "animal_sd": float(animals.std(ddof=1)),
        "positive_animals": int((animals > 0).sum()),
        "seed_sd_by_animal": dict(zip(FOLDS, values.std(axis=0, ddof=1).tolist())),
    }


def combine(root):
    runs = []
    for seed in PLAN["seeds"]:
        data = summary(root / f"esm{seed}")
        if data["plan"]["seed"] != seed:
            raise ValueError(f"Incorrect plan for {seed}")
        runs.append(data)
    for fold in FOLDS:
        fits = [run["fits"][fold] for run in runs]
        if any(fit["source"] != fits[0]["source"] for fit in fits):
            raise ValueError(f"Different corpus versions for {fold}")
        for arm in runs[0]["plan"]["arms"]:
            hashes = {fit["arms"][arm]["rank_hashes"][0] for fit in fits}
            if len(hashes) != len(runs):
                raise ValueError(f"Duplicate fit in {fold} {arm}")
    groups = {}
    for name, first in runs[0]["groups"].items():
        groups_by_seed = [run["groups"][name] for run in runs]
        if any(group["n"] != first["n"] for group in groups_by_seed):
            raise ValueError(f"Inconsistent target sets for {name}")
        stats = {"targets": first["targets"]}
        for metric in ("loss", "difference"):
            for key in first[metric]:
                matrix = np.array(
                    [[g[metric][key][fold] for fold in FOLDS] for g in groups_by_seed]
                )
                stats[key] = paired(matrix)
        groups[name] = stats

    for run in runs:
        save_json(HERE / f"verified-{run['plan']['seed']}.json", run)
    return {
        "protocol": digest(HERE / "repeat_plan.json"),
        "seeds": PLAN["seeds"],
        "groups": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    result = combine(parser.parse_args().root)
    save_json(HERE / "paired_repeats.json", result)
    for key, s in result["groups"]["primary"].items():
        if key != "targets":
            print(key, s["mean"], s["seed_sd"], s["seed_means"], s["positive_animals"])
