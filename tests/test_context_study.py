"""Regression tests for the paired context experiment."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from context_study.controls import simulated
from context_study.data import FOLDS, MAX_K, unpack
from context_study.network import Batches, HistoryModel, evaluate, fit, make_model
from context_study.run import check_keys, pilot_split
from vlrtools.corpus import Corpus


@pytest.mark.parametrize("arm,history", [("T0", 0), ("T1", 1), ("Tfull", MAX_K)])
@pytest.mark.parametrize("nt", [True, False])
def test_identity_visibility(arm, history, nt):
    torch.manual_seed(87)
    net = HistoryModel(40, np.arange(10), arm, 32, 4, 4, 0.1).eval()
    examples = []
    for k in (1, 2, 3, 4, 5, 6, 10):
        for j in range(1, k + 1):
            x = torch.arange(MAX_K + 2)
            x[k + 2 :] = -1
            if not nt:
                x[0] = -1
            forbidden = [i + 1 for i in range(1, k + 1) if i >= j or j - i > history]
            allowed = (
                [1]
                + ([0] if nt else [])
                + [i + 1 for i in range(1, j) if j - i <= history]
            )
            for positions in (
                [[i] for i in forbidden] + [forbidden] + [[i] for i in allowed]
            ):
                z = x.clone()
                z[positions] += 16
                examples.append((x, z, k, j, positions[0] in forbidden))
    xs, zs, ks, js, hidden = zip(*examples)
    k, j = torch.tensor(ks), torch.tensor(js)
    x, z = torch.stack(xs), torch.stack(zs)
    with torch.no_grad():
        diff = (net(x, k, j) - net(z, k, j)).abs().amax(-1)
    mask = torch.tensor(hidden)
    assert diff[mask].max().item() == 0
    assert (diff[~mask] > 1e-7).all()
    # Sanitization also precedes the first layer in training mode.
    net.train()
    torch.manual_seed(1)
    first = net(x[mask], k[mask], j[mask])
    torch.manual_seed(1)
    second = net(z[mask], k[mask], j[mask])
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_exact_public_mask_includes_suffix_and_respects_inner_split():
    slots = ["LRR1", "LRRv", "CP", "LRR-CT"]
    g = {
        (0, 1, 2, 3): {
            "tokens": np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 5]], np.int32),
            "animal": np.array([0, 1, 2]),
        }
    }
    data = unpack(Corpus(g, slots, 6, FOLDS))
    np.testing.assert_array_equal(data.public(data.animal == 2), [False, False, True])
    np.testing.assert_array_equal(data.public(data.animal == 0), [True, True, False])
    assert np.all(data.x[:, 0] == -1)
    assert data.targets(data.animal >= 0).tolist() == [[0, 1], [1, 1], [2, 1]]


def test_paired_targets_and_gradient_updates(tmp_path):
    data = simulated(2, 12, n=2400)
    outer = data.animal != 0
    tr, te = pilot_split(data, outer)
    assert not (tr & te).any() and np.array_equal(tr | te, outer)
    keys = data.keys(te, tr)
    config = {"width": 16, "layers": 2, "heads": 2, "dropout": 0.1}
    models = [
        make_model(data, tr, arm, config, 7, "cpu") for arm in ("T0", "T1", "Tfull")
    ]
    for model in models[1:]:
        for a, b in zip(models[0].parameters(), model.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    for model in models:
        b = Batches(model, data, te)
        np.testing.assert_array_equal(b.pairs[:, 1], keys["j"])
        np.testing.assert_array_equal(model.classes[b.y].numpy(), keys["truth"])
        start = model.head[-1].weight.detach().clone()
        info = fit(model, data, tr, seed=0, steps=3, batch=32, lr=0.001, decay=0.01)
        assert info["history"][-1]["step"] == 3
        assert not torch.equal(start, model.head[-1].weight)
        v = evaluate(model, data, te, 128)
        assert len(v) == len(keys["j"]) and (v >= 0).all()
    path = tmp_path / "aligned.npz"
    np.savez(path, **keys)
    check_keys(path, keys)
    keys["row"][0] += 1
    with pytest.raises(AssertionError):
        check_keys(path, keys)


def test_no_expansion_of_training_support():
    data = simulated(1, 4, n=60)
    tr = data.animal != 0
    data.x[0, 2] = 9
    model = make_model(
        data, tr, "T1", {"width": 16, "layers": 1, "heads": 2, "dropout": 0}, 4, "cpu"
    )
    assert model.classes.tolist() == [0, 1]
    with pytest.raises(ValueError, match="target outside"):
        Batches(model, data, ~tr)


def test_study_rollup_uses_equal_animal_weights_and_fails_closed(tmp_path, monkeypatch):
    """Tiny fixture for all 18 paired seed bundles. No real score is used."""
    import json

    from context_study import report
    from context_study.data import digest, save_json

    protocol = tmp_path / "protocol.json"
    config = json.loads(report.PROTOCOL.read_text())
    config["expected_private_targets"] = {"3": 27, "4": 21}
    save_json(protocol, config)
    monkeypatch.setattr(report, "PROTOCOL", protocol)
    manifest = {"protocol": digest(protocol), "folds": {}}
    for i, fold in enumerate(FOLDS):
        n = i + 4
        j = np.array([2, 3] + [4] * (n - 2))
        keys = {
            "row": np.arange(n),
            "j": j,
            "k": np.full(n, 4),
            "nt": j == 0,
            "terminal": j == 4,
            "public": np.arange(n) == n - 1,
            "truth": np.zeros(n, int),
        }
        counts = {
            a + s: np.ones(n)
            for a in ("prev2", "prev3", "layout_pos_prev")
            for s in ("", "_all")
        }
        table = tmp_path / f"{fold}.npz"
        np.savez(table, **keys, **counts)
        src = {"fold": fold, "corpus_sha256": "test", "vocabulary_sha256": "test"}
        manifest["folds"][fold] = {**src, "table_sha256": digest(table)}
        for seed in config["seeds"]:
            path = tmp_path / f"study-{fold}-{seed}"
            path.mkdir()
            np.savez(path / "targets.npz", **keys)
            arms = {}
            for arm in config["arms"]:
                score = path / f"{arm}.npy"
                np.save(score, np.ones(n) + (i + seed if arm == "T1" else 0))
                arms[arm] = {
                    "scores_sha256": digest(score),
                    "arm": arm,
                    "history": [{"step": 3000}],
                }
            desc = {
                "mode": "study",
                "outer_test_scored": True,
                "seed": seed,
                "protocol": digest(protocol),
                "config": config,
                "actual_optimizer": config["optimizer"],
                "source": src,
                "environment": {"code": {}},
                "arms": arms,
                "targets_sha256": digest(path / "targets.npz"),
            }
            save_json(path / "complete.json", desc)
    save_json(tmp_path / "manifest.json", manifest)
    result = report.collect(tmp_path, tmp_path)
    assert result["primary"]["mean"] == pytest.approx(3.5)
    assert result["primary"]["leave_out"][FOLDS[-1]] == pytest.approx(3)
    assert result["flag"]
    desc["mode"] = "pilot"
    save_json(path / "complete.json", desc)
    with pytest.raises(ValueError, match="Unmatched run"):
        report.collect(tmp_path, tmp_path)
    (path / "complete.json").rename(path / "incomplete.json")
    with pytest.raises(FileNotFoundError):
        report.collect(tmp_path, tmp_path)


def test_study_entry_on_artificial_data_only(tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    from pathlib import Path

    from context_study import run
    from context_study.data import digest, save_json

    data = simulated(2, 3, n=300)
    train = data.animal != 0
    fold = FOLDS[0]
    config = json.loads(run.PROTOCOL.read_text())
    config["network"].update(width=16, layers=1, heads=2)
    config["optimizer"].update(steps=2, batch=32)
    prot = tmp_path / "test.json"
    save_json(prot, config)
    monkeypatch.setattr(run, "PROTOCOL", prot)
    meta = {"fold": fold, "corpus_sha256": "test", "vocabulary_sha256": "test"}
    monkeypatch.setattr(run, "load", lambda f, r: (data, train, meta))
    table = tmp_path / f"{fold}.npz"
    np.savez(table, **data.keys(~train, train))
    manifest = {
        "folds": {fold: {**meta, "table_sha256": digest(table)}},
        "protocol": digest(prot),
        "data_code": digest(Path(run.__file__).with_name("data.py")),
    }
    save_json(tmp_path / "manifest.json", manifest)
    args = Namespace(
        fold=fold,
        mode="study",
        seed=0,
        device="cpu",
        root=tmp_path,
        out=tmp_path,
        counts=tmp_path,
    )
    run.run(args)
    folder = tmp_path / f"study-{fold}-0"
    stats = json.loads((folder / "complete.json").read_text())
    for arm in config["arms"]:
        model = make_model(data, train, arm, config["network"], 0, "cpu")
        model.load_state_dict(
            torch.load(folder / f"{arm}.pt", weights_only=True)["weights"]
        )
        np.testing.assert_allclose(
            evaluate(model, data, ~train, 32), np.load(folder / f"{arm}.npy")
        )
        assert stats["arms"][arm]["checkpoint_sha256"] == digest(folder / f"{arm}.pt")
    with pytest.raises(FileExistsError):
        run.run(args)

    from context_study import report, verify_study

    monkeypatch.setattr(report, "PROTOCOL", prot)
    monkeypatch.setattr(verify_study, "PROTOCOL", prot)
    sums = "".join(f"{digest(p)}  {p.name}\n" for p in folder.iterdir())
    (folder / "SHA256SUMS").write_text(sums)
    verify_study.verify(tmp_path, tmp_path, partial=True)
    (folder / "T1.pt").write_bytes(b"corrupt checkpoint")
    with pytest.raises(ValueError, match="File hash mismatch"):
        verify_study.verify(tmp_path, tmp_path, partial=True)
