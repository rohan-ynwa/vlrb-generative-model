"""Run one paired seed. The default is a local mechanics pilot, never a cloud launch."""

import argparse
import json
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .data import FOLDS, digest, load, save_json, support
from .network import evaluate, fit, make_model

PROTOCOL = Path(__file__).with_name("protocol.json")


def environment(device):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    paths = [Path(__file__).with_name(f + ".py") for f in ("run", "data", "network")]
    paths.append(Path(__file__).resolve().parents[1] / "vlrtools/corpus.py")
    return {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "device": str(device),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git": commit,
        "code": {p.name: digest(p) for p in paths},
    }


def pilot_split(data, outer_train):
    # No outer test rows or losses. Move accidental gaps in target support back to training.
    val = np.zeros(len(outer_train), bool)
    val[
        np.random.default_rng(181).choice(
            np.flatnonzero(outer_train), 1024, replace=False
        )
    ] = True
    train = outer_train & ~val
    known = support(data, train)
    val &= np.isin(data.x[:, 2:], np.r_[-1, known]).all(axis=1)
    val &= data.x[:, :2].max(axis=1) <= data.x[train].max()
    if not val.any() or (val & ~outer_train).any():
        raise ValueError("Pilot split failed")
    return outer_train & ~val, val


def check_keys(file, keys):
    with np.load(file) as ref:
        for key, val in keys.items():
            np.testing.assert_array_equal(ref[key], val, err_msg=key)


def run(a):
    config = json.loads(PROTOCOL.read_text())
    if a.seed not in config["seeds"]:
        raise ValueError("Unplanned seed")
    device = torch.device(a.device)
    data, train, meta = load(a.fold, a.root)
    test = ~train
    opt = config["optimizer"].copy()
    if a.mode in ("pilot", "benchmark"):
        train, test = pilot_split(data, train)
        if a.mode == "pilot":
            opt.update(steps=12, batch=256)
        else:
            opt.update(steps=5)
    keys = data.keys(test, train)
    if a.mode == "study":
        manifest = json.loads((a.counts / "manifest.json").read_text())
        reference = manifest["folds"][a.fold]
        if manifest["protocol"] != digest(PROTOCOL) or manifest["data_code"] != digest(
            Path(__file__).with_name("data.py")
        ):
            raise ValueError("Recheck protocol or data code")
        for key, val in meta.items():
            if reference[key] != val:
                raise ValueError("Unexpected input " + key)
        table = a.counts / f"{a.fold}.npz"
        if digest(table) != reference["table_sha256"]:
            raise ValueError("Changed count scores")
        check_keys(table, keys)
    tag = f"{a.mode}-{a.fold}-{a.seed}"
    folder = a.out / tag
    folder.mkdir(parents=True, exist_ok=False)
    env = environment(device)
    settings = {
        "mode": a.mode,
        "source": meta,
        "seed": a.seed,
        "protocol": digest(PROTOCOL),
        "config": config,
        "actual_optimizer": opt,
        "environment": env,
        "fit_rows": int(train.sum()),
        "scored_rows": int(test.sum()),
        "scored_targets": len(keys["j"]),
        "outer_test_scored": a.mode == "study",
    }
    save_json(folder / "plan.json", settings)
    np.savez_compressed(folder / "targets.npz", **keys)
    results = {}
    for arm in config["arms"]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        net = make_model(data, train, arm, config["network"], a.seed, device)
        stats = fit(net, data, train, a.seed, **opt)
        t = time.perf_counter()
        pred = evaluate(net, data, test, opt["batch"])
        stats.update(
            eval_seconds=time.perf_counter() - t,
            arm=arm,
            limit=net.limit,
            peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if platform.system() == "Darwin" else 1024),
            peak_cuda_mb=torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda"
            else None,
        )
        scorefile = folder / f"{arm}.npy"
        np.save(scorefile, pred)
        stats["scores_sha256"] = digest(scorefile)
        if a.mode == "study":
            ck = folder / f"{arm}.pt"
            torch.save(
                {
                    "weights": net.state_dict(),
                    "arm": arm,
                    "n_input": net.n_input,
                    "network": config["network"],
                    "protocol": settings["protocol"],
                },
                ck,
            )
            stats["checkpoint_sha256"] = digest(ck)
        else:
            # Verify the checkpoint format on the training-only pilot split without retaining pilot weights.
            import io

            buf = io.BytesIO()
            torch.save(net.state_dict(), buf)
            buf.seek(0)
            twin = make_model(data, train, arm, config["network"], a.seed, device)
            twin.load_state_dict(
                torch.load(buf, map_location=device, weights_only=True)
            )
            np.testing.assert_allclose(
                evaluate(twin, data, test, opt["batch"]), pred, rtol=1e-6
            )
            stats["checkpoint_roundtrip"] = True
            del twin, buf
        results[arm] = stats
        save_json(folder / f"{arm}.json", stats)
        print(tag, arm, stats["seconds"], stats["peak_rss_mb"], flush=True)
        del net
    save_json(
        folder / "complete.json",
        dict(**settings, arms=results, targets_sha256=digest(folder / "targets.npz")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["pilot", "benchmark", "study"], default="pilot")
    p.add_argument("--fold", choices=FOLDS, default="ATAGAT")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path("work/vocab6"))
    p.add_argument("--counts", type=Path, default=Path("work/context_v1/counts"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(p.parse_args())
