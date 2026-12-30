"""Small input-only contract checks, no encoder, network requests or training."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("transformers")
from esm_followup import distributed as study


def make_input():
    source = study.Inputs.__new__(study.Inputs)
    source.rows = SimpleNamespace(
        x=np.array([[1, 2, 3, 4, 5, 6], [-1, 2, 3, 4, 5, 6]]),
        k=np.array([4, 4]),
    )
    source.features = np.repeat(np.arange(10)[:, None], 24, axis=1)
    source.vocab = np.arange(10)
    return source


def test_visibility(monkeypatch):
    monkeypatch.setattr(study, "DEVICE", "cpu")
    data = make_input()
    rows = np.arange(2)
    for full in (False, True):
        x, side, y = data.batch(rows, 3, full)
        assert x.shape[1] == (50 if full else 26)
        assert x[0, 0] == 0 and x[0, -1] == 2
        assert x[0, -25:-1].tolist() == [4] * 24
        assert side[1].tolist() == [0, 3, 4, 3]
        for i in (2, 3, 4, 5):
            data.rows.x[0, i] += 1
            new_x, new_side, new_y = data.batch(rows, 3, full)
            assert (x != new_x).any().item() == (i == 3 or (full and i == 2))
            assert (y != new_y).any().item() == (i == 4)
            assert (new_side == side).all()
            data.rows.x[0, i] -= 1


def test_global_schedule():
    source = make_input()
    source.by_j = {2: np.arange(20), 3: np.arange(15)}
    source.js = np.array([2, 3])
    source.freq = np.array([20 / 35, 15 / 35])
    left, right = list(source.schedule(5)), list(source.schedule(5))
    for (a, j), (b, k) in zip(left, right):
        assert j == k
        np.testing.assert_array_equal(a, np.r_[np.split(a, 2)[0], np.split(b, 2)[1]])


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("initialised", [False, True])
def test_encoder_visibility_at_every_query(monkeypatch, full, initialised):
    model_dir = study.Path("work/esm_probe/model")
    if not (model_dir / "model.safetensors").exists():
        pytest.skip("Requires local ESM-2 8M checkpoint")
    assert study.digest(model_dir / "model.safetensors") == study.P["encoder_sha256"]
    torch = study.torch
    monkeypatch.setattr(study, "MODEL", model_dir)
    monkeypatch.setattr(study, "DEVICE", torch.device("cpu"))
    torch.manual_seed(13)
    data = make_input()
    data.size = 20
    data.vocab = np.arange(data.size)
    data.features = np.repeat((data.vocab + 4)[:, None], 24, axis=1)
    x = np.tile(np.arange(12), (11, 1))
    x[np.arange(1, 11), np.arange(2, 12)] = 14
    data.rows = SimpleNamespace(x=x, k=np.full(11, 10))
    model = study.Readout(data, initialised).eval()
    with torch.no_grad():
        for j in range(2, 11):
            tokens, side, targets = data.batch(np.arange(11), j, full)
            logits = model(tokens, side)
            changed = (logits[1:] != logits[0]).any(dim=1)
            expected = set(range(j - 1)) if full else {j - 2}
            assert set(np.flatnonzero(changed.numpy())) == expected
            assert (side == side[0]).all()
            assert (targets != targets[0]).nonzero().item() == j
