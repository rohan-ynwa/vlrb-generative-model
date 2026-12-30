"""Each example has exactly one query. Hidden identities never enter an embedding."""

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import MAX_K, support

HISTORY = {"T0": 0, "T1": 1, "T2": 2, "Tfull": MAX_K}


class HistoryModel(nn.Module):
    def __init__(self, n_input, classes, arm, width, layers, heads, dropout):
        super().__init__()
        self.limit = HISTORY[arm]
        self.arm = arm
        self.n_input = n_input
        # Distinct specials for absent NT/padding, historical mask and query.
        self.ident = nn.Embedding(n_input + 3, width)
        self.pos = nn.Embedding(MAX_K + 2, width)
        self.length = nn.Embedding(MAX_K + 1, width)
        self.nt = nn.Embedding(2, width)
        block = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(classes)))
        self.register_buffer("classes", torch.as_tensor(classes, dtype=torch.long))
        self.register_buffer("positions", torch.arange(MAX_K + 2))
        self.register_buffer(
            "causal", torch.ones(MAX_K + 2, MAX_K + 2, dtype=torch.bool).triu(1)
        )

    def sanitize(self, x, j):
        # j is one-based within LRRv. Absolute query index is j+1.
        q = j[:, None] + 1
        pos = self.positions[: x.shape[1]]
        ids = x.masked_fill(x < 0, self.n_input)
        ids = ids.masked_fill((pos >= 2) & (pos < q - self.limit), self.n_input + 1)
        ids = ids.masked_fill(pos >= q, self.n_input + 2)
        return ids

    def forward(self, x, k, j):
        ids = self.sanitize(x, j)
        size = ids.shape[1]
        h = self.ident(ids) + self.pos(self.positions[:size])
        h = h + self.length(k)[:, None] + self.nt((x[:, 0] >= 0).long())[:, None]
        h = self.body(h, mask=self.causal[:size, :size])
        return self.head(h[torch.arange(len(j), device=x.device), j + 1])


def make_model(data, train, arm, config, seed, device):
    torch.manual_seed(seed)
    return HistoryModel(
        int(data.x[train].max()) + 1, support(data, train), arm, **config
    ).to(device)


class Batches:
    def __init__(self, model, data, selected):
        self.device = model.classes.device
        allowed = model.classes.cpu().numpy()
        self.pairs = data.targets(selected)
        row, j = self.pairs.T
        labels = data.x[row, j + 1]
        y = np.searchsorted(allowed, labels)
        if (y >= len(allowed)).any() or not np.array_equal(allowed[y], labels):
            raise ValueError("Variable target outside training support")
        self.x = data.x
        if data.x[selected, :2].max() >= model.n_input:
            raise ValueError("Upstream context outside training vocabulary")
        self.k = data.k
        self.y = y

    def get(self, i):
        row, j = self.pairs[i].T
        # Truncate at the largest query in this batch. Other rows are masked individually.
        return tuple(
            torch.as_tensor(a, dtype=torch.long, device=self.device)
            for a in (self.x[row, : j.max() + 2], self.k[row], j, self.y[i])
        )


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def fit(model, data, train, seed, steps, batch, lr, decay):
    b = Batches(model, data, train)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    history = []
    model.train()
    synchronize(b.device)
    start = time.perf_counter()
    step = 0
    while step < steps:
        order = rng.permutation(len(b.y))
        # Skip a random remainder instead of overweighting a tiny batch.
        for offset in range(0, max(1, len(order) - batch + 1), batch):
            x, k, j, y = b.get(order[offset : offset + batch])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, k, j), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            if step == 1 or step % 50 == 0 or step == steps:
                value = loss.detach().item() / math.log(2)
                history.append(
                    {
                        "step": step,
                        "batch_bits": value,
                        "seconds": time.perf_counter() - start,
                    }
                )
            if step == steps:
                break
    synchronize(b.device)
    return {
        "seconds": time.perf_counter() - start,
        "targets": len(b.y),
        "history": history,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def evaluate(model, data, selected, batch):
    model.eval()
    b = Batches(model, data, selected)
    losses = []
    for i in range(0, len(b.y), batch):
        x, k, j, y = b.get(slice(i, i + batch))
        losses.append(
            F.cross_entropy(model(x, k, j), y, reduction="none").cpu().numpy()
        )
    v = np.concatenate(losses).astype(np.float64) / math.log(2)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite test loss")
    return v
