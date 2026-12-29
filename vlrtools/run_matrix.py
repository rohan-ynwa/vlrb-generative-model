#!/usr/bin/env python3
"""Run the whole fold x seed matrix in one process.

The first full run invoked the trainer once per fold and seed, so it parsed the same
307MB token file eighteen times, about a hundred seconds each, with the GPU idle
throughout. That was roughly a third of the wall clock spent re-reading a file that
never changes. Here the corpus is loaded once and every cell of the matrix reuses it.

Folds are independent, so several run concurrently on the same device. The model is five
million parameters over seven-token sequences, so the limit is not GPU memory; it is that
the Python side of each worker wants a core. Keep --workers at or below the vCPU count.

Each cell writes its own result file as it finishes, so a run that dies partway keeps
everything already done. Every result carries its own training history, because the
point of a convergence check is lost if a pipe in a job script can delete the evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from vlrtools import train as T
from vlrtools.corpus import load_corpus, shuffle_corpus, slot_vocab_mask

_SHARED = {}


def provenance(tokens_path: str) -> dict:
    """Everything needed to tell later which corpus and which stack produced a number.

    Without the input checksum a result file cannot be attributed to a corpus, and this
    run compares a synthetic corpus against a real one in the same output tree.
    """
    h = hashlib.sha256()
    with open(tokens_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    out = {"tokens_path": os.path.basename(tokens_path),
           "tokens_sha256": h.hexdigest(),
           "torch": torch.__version__,
           "cuda": getattr(torch.version, "cuda", None),
           # deliberately NOT torch.cuda.get_device_name here: initialising CUDA in the
           # parent makes every forked worker fail with "Cannot re-initialize CUDA in
           # forked subprocess". The device name is recorded per cell instead.
           "device_name": None}
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    # The instance is a file sync without .git, so the launcher passes the commit in.
    out["git_commit"] = run(["git", "rev-parse", "HEAD"]) or os.environ.get("LAMPREY_GIT_COMMIT")
    # IMDSv2 is required on the instance: a bare GET is a 401, hence the token first.
    imds = "http://169.254.169.254/latest"
    token = run(["curl", "-s", "--max-time", "2", "-X", "PUT",
                 "-H", "X-aws-ec2-metadata-token-ttl-seconds: 60", f"{imds}/api/token"])
    for key in ("ami-id", "instance-type"):
        out[key.replace("-", "_")] = run(
            ["curl", "-s", "--max-time", "2", "-H", f"X-aws-ec2-metadata-token: {token}",
             f"{imds}/meta-data/{key}"]) if token else None
    return out


def _init(tokens_path: str, variable_slot: str, strata_path: str = None):
    """Load the corpus once per worker process."""
    corpus = load_corpus(tokens_path)
    _SHARED["corpus"] = corpus
    _SHARED["mask_np"] = slot_vocab_mask(corpus)
    _SHARED["variable_slot"] = corpus.slot_index[variable_slot]
    _SHARED["strata"] = ({int(k): v for k, v in json.load(open(strata_path)).items()}
                         if strata_path else None)


def _cell(animal: str, seed: int, cfg: dict, out_dir: str) -> dict:
    corpus = _SHARED["corpus"]
    device = T.device_for(cfg["device"])
    mask = torch.as_tensor(_SHARED["mask_np"], device=device)
    variable_slot = _SHARED["variable_slot"]

    args = argparse.Namespace(**{k: v for k, v in cfg.items() if k != "provenance"})
    test = corpus.subset([animal])
    train_c = corpus.subset([animal], exclude=True)
    n_before = len(test)
    if not cfg["keep_public"]:
        test = test.drop_public(T._public_of(corpus, animal))

    out = {"fold": animal, "seed": seed, "device": str(device),
           "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "config": {k: cfg[k] for k in ("width", "layers", "heads", "dropout", "lr",
                                          "weight_decay", "epochs", "steps", "batch_size")},
           "train_molecules": len(train_c), "test_molecules": len(test),
           "eval_public_removed": n_before - len(test), "keep_public": cfg["keep_public"]}
    t0 = time.time()
    fitted = {}
    for arm in ("real", "shuffled"):
        # one oversized cell must not take the corpus down with it
        for attempt in range(3):
            try:
                corpus_arm = train_c if arm == "real" else shuffle_corpus(
                    train_c, np.random.default_rng(seed + 9000), within_animal=True,
                    only=cfg["shuffle_slots"], strata=_SHARED["strata"])
                started = time.time()
                model = T.fit(corpus_arm, mask, variable_slot, args, device, seed,
                              log=lambda m: None)
                out[arm] = T.evaluate(model, test, mask, variable_slot, device,
                                      args.batch_size)
                out[arm]["fit_seconds"] = time.time() - started
                out[arm]["history"] = model.history
                out[arm]["batch_size_used"] = args.batch_size
                fitted[arm] = model
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                args.batch_size //= 2
                if attempt == 2 or args.batch_size < 64:
                    raise
    if cfg["save_models"]:
        # Nothing was ever checkpointed, so every follow-up question cost a full retrain
        # and nothing could be asked of a finished run. Sampling in particular needs the
        # fitted weights, not just its scores.
        for arm, model in fitted.items():
            torch.save({"state_dict": model.state_dict(),
                        "n_tokens": corpus.n_tokens, "n_slots": len(corpus.slot_types),
                        "config": out["config"], "fold": animal, "seed": seed, "arm": arm},
                       os.path.join(out_dir, f"model_{animal}_seed{seed}_{arm}.pt"))
    out["delta_dep_sym"] = out["shuffled"]["h_sym_bits"] - out["real"]["h_sym_bits"]
    out["delta_dep_raw"] = out["shuffled"]["h_raw_bits"] - out["real"]["h_raw_bits"]
    out["total_seconds"] = time.time() - t0
    out["provenance"] = cfg["provenance"]
    # atomic: a periodic uploader must never copy a half-written file
    path = os.path.join(out_dir, f"fold_{animal}_seed{seed}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, path)
    return {"fold": animal, "seed": seed, "delta_dep_sym": out["delta_dep_sym"],
            "seconds": out["total_seconds"]}


def main(a) -> int:
    os.makedirs(a.out_dir, exist_ok=True)
    probe = load_corpus(a.tokens)
    animals = a.folds or probe.animals()
    seeds = [int(s) for s in a.seeds.split()]
    cells = [(an, sd) for an in animals for sd in seeds]
    del probe
    print(json.dumps({"animals": animals, "seeds": seeds, "cells": len(cells),
                      "workers": a.workers}), flush=True)

    cfg = {k: getattr(a, k) for k in ("width", "layers", "heads", "dropout", "lr",
                                      "weight_decay", "epochs", "steps", "batch_size",
                                      "device")}
    cfg["keep_public"] = a.keep_public
    cfg["shuffle_slots"] = a.shuffle_slots
    cfg["save_models"] = a.save_models
    cfg["context"] = a.context
    cfg["provenance"] = provenance(a.tokens)
    print(json.dumps({"provenance": cfg["provenance"]}), flush=True)
    t0 = time.time()
    done = 0
    # spawn, not fork: workers initialise CUDA themselves and a forked child cannot.
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(a.tokens, a.variable_slot, a.strata_json),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_cell, an, sd, cfg, a.out_dir): (an, sd) for an, sd in cells}
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            print(json.dumps({**r, "done": done, "of": len(cells),
                              "elapsed_s": round(time.time() - t0)}), flush=True)
    summary = {"all_done": done, "expected": len(cells),
               "complete": done == len(cells),
               "total_seconds": round(time.time() - t0),
               "provenance": cfg["provenance"]}
    with open(os.path.join(a.out_dir, "_COMPLETE.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary), flush=True)
    return 0 if done == len(cells) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--folds", nargs="*")
    p.add_argument("--seeds", default="0 1 2")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--variable-slot", default="LRRv")
    p.add_argument("--device", default="auto")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--steps", type=int, default=0,
                   help="target optimisation steps, overriding --epochs. Corpora that "
                        "differ in size must be matched on steps or the smaller arm is "
                        "undertrained relative to the larger.")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--context", type=int, default=0,
                   help="visible history in modules; 0 unrestricted.")
    p.add_argument("--save-models", action="store_true",
                   help="checkpoint both arms' weights beside each result, so a later "
                        "question does not need a retrain.")
    p.add_argument("--strata-json", default=None,
                   help="{token_id: stratum} map. The null arm then permutes only within "
                        "a stratum, so the endpoint measures identity BEYOND it.")
    p.add_argument("--shuffle-slots", nargs="*", default=None,
                   help="shuffle only these slot types in the null arm. Attributes the "
                        "endpoint to a slot, which shuffling every column cannot.")
    p.add_argument("--keep-public", action="store_true",
                   help="do NOT apply the registered exclusion. Contaminated baseline only.")
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
