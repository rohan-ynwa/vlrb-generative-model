"""Offline verification of small distributed run artifacts. No training or model loading."""

import argparse
import json
from pathlib import Path

import numpy as np

from context_study.data import FOLDS, digest, save_json
from context_study.report import KEYS

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "prefix_plan.json").read_text())


def check(root, fold, plan):
    info = json.loads((root / (fold + ".json")).read_text())
    path = root / (fold + ".npz")
    assert digest(path) == info["table"]
    assert info["source"]["fold"] == fold and info["plan"] == plan
    assert info["code"] == digest(HERE / "distributed.py")
    assert len({n["host"] for n in info["nodes"]}) == 2
    assert {n["rank"] for n in info["nodes"]} == {0, 1}
    for arm in plan["arms"]:
        arm_info = info[arm]
        assert (
            len(arm_info["rank_hashes"]) == 2 and len(set(arm_info["rank_hashes"])) == 1
        )
        assert (
            arm_info["encoder_change"] > 0
            and arm_info["history"][-1][0] == plan["steps"]
        )
    with np.load(path) as f:
        t = {k: f[k] for k in f.files}
    counts = Path("work/context_v1/counts")
    ref = json.loads((counts / "manifest.json").read_text())["folds"][fold]
    assert digest(counts / (fold + ".npz")) == ref["table_sha256"]
    assert all(ref[k] == v for k, v in info["source"].items())
    with np.load(counts / (fold + ".npz")) as f:
        for k in KEYS:
            np.testing.assert_array_equal(f[k], t[k])
    valid = t["j"] >= 3
    for arm in plan["arms"]:
        assert t[arm].shape == valid.shape and np.isfinite(t[arm]).all()
        assert (t[arm][~valid] == 0).all() and (t[arm][valid] > 0).all()
    assert t["seen"].dtype == bool and t["seen"].shape == valid.shape
    assert not (valid & t["public"] & ~t["seen"]).any()
    return t


def summary(root):
    bench = json.loads((root / "benchmark.json").read_text())
    assert (
        len(bench["hashes"]) == 2
        and len(set(bench["hashes"])) == 1
        and bench["step_delta"] < 1.0e-5
    )
    assert bench["global_batch"] == PLAN["global_batch"] and bench["steps_timed"] == 30
    for mode in ("one", "two"):
        assert np.isclose(
            bench[mode]["seconds"] * bench[mode]["targets_per_sec"],
            bench["steps_timed"] * bench["global_batch"],
        )
    assert np.isclose(
        bench["speedup"], bench["one"]["seconds"] / bench["two"]["seconds"]
    )
    complete = json.loads((root / "complete.json").read_text())
    assert set(complete) == set(FOLDS)
    plan = json.loads((root / (FOLDS[0] + ".json")).read_text())["plan"]
    assert plan == dict(PLAN, seed=plan["seed"])
    out = {"plan": plan, "benchmark": bench, "groups": {}, "fits": {}}
    for f in FOLDS:
        t = check(root, f, plan)
        assert digest(root / (f + ".npz")) == complete[f]
        info = json.loads((root / (f + ".json")).read_text())
        # Keep evidence of synchronization and the software versions, omit hostnames.
        out["fits"][f] = {
            "table": complete[f],
            "code": info["code"],
            "source": info["source"],
            "nodes": [
                {k: v for k, v in n.items() if k != "host"} for n in info["nodes"]
            ],
            "arms": {
                arm: {k: v for k, v in info[arm].items() if k != "history"}
                for arm in plan["arms"]
            },
        }
        private = (t["j"] >= 3) & ~t["public"]
        masks = {
            "primary": private,
            "j4": private & (t["j"] >= 4),
            "k4": private & (t["k"] == 4),
            "seen": private & t["seen"],
            "new": private & ~t["seen"],
            "shared": (t["j"] >= 3) & t["public"],
        }
        for name, mask in masks.items():
            g = out["groups"].setdefault(name, {"n": {}, "loss": {}, "difference": {}})
            g["n"][f] = int(mask.sum())
            for arm in plan["arms"]:
                g["loss"].setdefault(arm, {})[f] = float(t[arm][mask].mean())
            pre = t["pre_one"] - t["pre_full"]
            rnd = t["random_one"] - t["random_full"]
            for key, value in {
                "history_pre": pre,
                "history_random": rnd,
                "interaction": pre - rnd,
                "transfer_one": t["random_one"] - t["pre_one"],
                "transfer_full": t["random_full"] - t["pre_full"],
            }.items():
                g["difference"].setdefault(key, {})[f] = float(value[mask].mean())
    for g in out["groups"].values():
        g["targets"] = sum(g["n"].values())
        g["means"] = {
            k: float(np.mean(list(vals.values())))
            for k, vals in {**g["loss"], **g["difference"]}.items()
        }
        g["wins"] = {
            k: sum(x > 0 for x in vals.values()) for k, vals in g["difference"].items()
        }
    assert out["groups"]["primary"]["targets"] == 81588
    assert out["groups"]["new"]["targets"] == 29014
    previous = json.loads(
        (HERE.parent / "context_study/local/prefix.json").read_text()
    )["groups"]
    for group, original in [
        ("primary", "private"),
        ("new", "private_new"),
        ("seen", "private_seen"),
        ("shared", "shared"),
    ]:
        assert out["groups"][group]["n"] == previous[original]["n"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    data = summary(p.parse_args().root)
    save_json(HERE / ("verified-" + str(data["plan"]["seed"]) + ".json"), data)
    for key, g in data["groups"].items():
        print(key, g["targets"], g["means"], g["wins"])
