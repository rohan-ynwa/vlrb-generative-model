"""Check all saved study files locally and reproduce the paired analysis offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import FOLDS, digest, save_json
from .report import PROTOCOL, collect, read_seed


def check_bundle(folder, counts, fold, seed):
    config = json.loads(PROTOCOL.read_text())
    expected = {"targets.npz", "complete.json", "plan.json"}
    expected.update(
        f"{arm}.{ext}" for arm in config["arms"] for ext in ("json", "pt", "npy")
    )
    files = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if name not in expected or name in files:
            raise ValueError(f"Unexpected file {name}")
        files[name] = sha
    if files.keys() != expected:
        raise ValueError(f"Incomplete bundle {folder}")
    for name, sha in files.items():
        if digest(folder / name) != sha:
            raise ValueError(f"File hash mismatch {folder / name}")

    manifest = json.loads((counts / "manifest.json").read_text())
    ref = manifest["folds"][fold]
    table = counts / f"{fold}.npz"
    if digest(table) != ref["table_sha256"]:
        raise ValueError(f"Count table mismatch {fold}")
    with np.load(table) as keys:
        _, code = read_seed(folder, keys, ref, seed, config)
    base = Path(__file__).resolve().parent
    for name in ("data.py", "network.py", "run.py", "corpus.py"):
        src = base.parent / "vlrtools" if name == "corpus.py" else base
        if code[name] != digest(src / name):
            raise ValueError(f"Code mismatch {name}")

    result = json.loads((folder / "complete.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    if any(result[k] != v for k, v in plan.items()):
        raise ValueError(f"Plan mismatch {folder}")
    for arm in config["arms"]:
        stats = result["arms"][arm]
        if stats != json.loads((folder / f"{arm}.json").read_text()):
            raise ValueError(f"Stats mismatch {arm}")
        if files[f"{arm}.pt"] != stats["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch {arm}")
        if not all(np.isfinite(t["batch_bits"]) for t in stats["history"]):
            raise ValueError(f"Non-finite training loss {arm}")
    print(f"Verified {folder.name}", flush=True)


def verify(root, counts, partial=False):
    plan = json.loads(PROTOCOL.read_text())
    complete = 0
    for fold in FOLDS:
        for seed in plan["seeds"]:
            folder = root / f"study-{fold}-{seed}"
            if partial and not (folder / "SHA256SUMS").exists():
                continue
            check_bundle(folder, counts, fold, seed)
            complete += 1
    if partial:
        print(f"{complete} bundles verified. Skipping analysis.")
        return
    local = collect(root, counts)
    remote = json.loads((root / "paired.json").read_text())
    # Permit only roundoff from different processor architectures.
    def compare(a, b):
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for k in a:
                compare(a[k], b[k])
        elif isinstance(a, (float, list)) and isinstance(b, (float, list)):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        elif a != b:
            raise ValueError("Paired result mismatch")
    compare(local, remote)
    save_json(root / "local-paired.json", local)
    print("Reproduced paired report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--counts", type=Path, default=Path("work/context_v1/counts"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.counts, args.partial)
