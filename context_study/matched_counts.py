"""Compare count predictors and transformers with the same visible module identities."""

import json
from pathlib import Path

import numpy as np

from .counts import GRID, blend
from .data import FOLDS, digest, load, save_json, support
from .report import KEYS

HERE = Path(__file__).parent
LOCAL = HERE / "local"
COUNTS = Path("work/context_v1/counts")


def contexts(data, rows, j):
    x = data.x
    nt, first = x[rows, 0], x[rows, 1]
    layout = (data.k[rows], j, nt >= 0)
    prev = x[rows, j]
    yield "layout", layout
    yield "layout_first", (*layout, first)
    yield "C0", (*layout, first, nt)
    yield "pooled_prev", (prev,)
    yield "layout_pos_prev", (*layout, prev)
    yield "prev_first", (*layout, prev, first)
    yield "prev_both", (*layout, prev, first, nt)
    yield "C2", (*layout, prev, first, nt, np.where(j >= 3, x[rows, j - 1], -1))
    older = [
        np.where(j > lag, x[rows, np.maximum(2, j + 1 - lag)], -1)
        for lag in range(2, int(j.max()))
    ]
    yield "Cfull", (*layout, prev, first, nt, *older)


def encode(columns):
    # Joint integer codes are used only for exact equality. No frequency is fitted here.
    a = np.ascontiguousarray(np.column_stack(columns), dtype=np.int32)
    keys = a.view(np.dtype((np.void, a.itemsize * a.shape[1]))).ravel()
    return np.unique(keys, return_inverse=True)[1].ravel()


def count(codes, fit, test):
    return np.bincount(codes[fit], minlength=int(codes.max()) + 1)[codes[test]]


def select(options, predict, eligible):
    def risk(value):
        return np.mean(
            [
                -np.log2(predict(i, value)[mask]).mean()
                for i, mask in enumerate(eligible[:-1])
            ]
        )

    return min(options, key=risk)


def fit_counts(data, train):
    rows, j = data.targets(np.ones(len(train), bool)).T
    rows, j = rows[j >= 2], j[j >= 2]
    y = data.x[rows, j + 1]
    splits = []
    for val in np.unique(data.animal[train]):
        fit = train & (data.animal != val)
        test = (data.animal == val) & ~data.public(fit)
        splits.append((fit[rows], test[rows]))
    splits.append((train[rows], ~train[rows]))
    size = len(support(data, train))
    marginal = [
        (count(y, fit, test) + 0.1) / (fit.sum() + 0.1 * size) for fit, test in splits
    ]
    params, scores = {}, {}
    for name, columns in contexts(data, rows, j):
        if name in ("layout", "pooled_prev"):
            prior = marginal
        context = encode(columns)
        joint = encode((context, y))
        tables = [
            (count(joint, fit, test), count(context, fit, test)) for fit, test in splits
        ]
        start = {"C2": 3, "Cfull": 4}.get(name, 2)
        eligible = [j[test] >= start for _, test in splits]
        beta = select(
            GRID, lambda i, b, p=prior, t=tables: blend(p[i], t[i], b), eligible
        )
        params[name] = str(beta)
        prior = [
            np.where(ok, blend(p, table, beta), p)
            for p, table, ok in zip(prior, tables, eligible)
        ]
        if name == "C0":
            zero = prior
        if name == "prev_both":
            weight = select(
                np.arange(11) / 10,
                lambda i, w, p=prior, z=zero: w * z[i] + (1 - w) * p[i],
                eligible,
            )
            params["weight_C0"] = float(weight)
            prior = [weight * a + (1 - weight) * b for a, b in zip(zero, prior)]
            name = "C1"
        if name in ("layout_pos_prev", "C0", "C1", "C2", "Cfull"):
            scores[name] = -np.log2(prior[-1])
    return scores, params


def compare():
    primary = json.loads((LOCAL / "paired.json").read_text())
    manifest = json.loads((COUNTS / "manifest.json").read_text())
    result = {
        "plan": digest(HERE / "count_match_plan.json"),
        "params": {},
        "groups": {},
    }
    for fold in FOLDS:
        data, train, meta = load(fold)
        keys = data.keys(~train, train)
        ref = manifest["folds"][fold]
        if (
            any(ref[k] != v for k, v in meta.items())
            or digest(COUNTS / f"{fold}.npz") != ref["table_sha256"]
        ):
            raise ValueError(f"Unexpected sources for {fold}")
        scores, params = fit_counts(data, train)
        result["params"][fold] = params
        valid = keys["j"] >= 2
        with np.load(COUNTS / f"{fold}.npz") as t:
            for key in KEYS:
                np.testing.assert_array_equal(t[key], keys[key])
            np.testing.assert_allclose(
                scores["layout_pos_prev"],
                t["layout_pos_prev"][valid],
                atol=1.0e-10,
                rtol=0,
            )
            scores["prev2"] = t["prev2"][valid]
        j, k, shared = [keys[key][valid] for key in ("j", "k", "public")]
        for key, mask in {
            "private/j3plus": (j >= 3) & ~shared,
            "private/j4plus": (j >= 4) & ~shared,
            "private/k4_j3plus": (j >= 3) & (k == 4) & ~shared,
            "shared": (j >= 3) & shared,
        }.items():
            g = result["groups"].setdefault(
                key, {"targets": {}, "loss": {}, "gain": {}}
            )
            g["targets"][fold] = int(mask.sum())
            losses = {name: float(v[mask].mean()) for name, v in scores.items()}
            if key != "shared":
                original = primary["groups"][key]
                if original["targets"][fold] != mask.sum():
                    raise ValueError("Target count changed")
                for arm in ("T0", "T1", "Tfull"):
                    losses[arm] = original["loss"][arm][fold]
            for name, val in losses.items():
                g["loss"].setdefault(name, {})[fold] = val
            for a, b in [
                ("layout_pos_prev", "prev2"),
                ("C0", "C1"),
                ("C1", "C2"),
                ("C1", "Cfull"),
                ("C1", "T1"),
                ("Cfull", "Tfull"),
            ]:
                if b in losses:
                    g["gain"].setdefault(a + "-" + b, {})[fold] = losses[a] - losses[b]
        print(fold, params, flush=True)
    for key, g in result["groups"].items():
        g["means"] = {
            k: float(np.mean(list(v.values())))
            for k, v in {**g["loss"], **g["gain"]}.items()
        }
        g["positive"] = {
            k: sum(x > 0 for x in v.values()) for k, v in g["gain"].items()
        }
        print(key, g["means"], g["positive"])
    return result


if __name__ == "__main__":
    save_json(LOCAL / "matched_counts.json", compare())
