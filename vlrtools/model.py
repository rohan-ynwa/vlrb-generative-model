#!/usr/bin/env python3
"""The generative assembly model: an autoregressive factorisation over module tokens.

A molecule is a short sequence of module tokens with slot types attached. The model
factorises it as

    P(t) = P_hat(M) * prod_j P(t_j | t_1..t_{j-1}, s_j)

where P_hat(M) is the additively smoothed module-count distribution from the training
animals, held fixed and shared between arms so it cancels in the endpoint.

Three things make the likelihood exact rather than approximate:

  * The head is masked to the vocabulary of the slot being predicted, so each factor is
    a distribution over V_{s_j} and not over the union of all slots. Without this the
    factors would not normalise to one over the support the molecule actually has.
  * The length term is a proper distribution over module counts.
  * The order average below is over a group acting on the sequence, so it preserves
    normalisation.

The primary likelihood averages over the orderings of the variable slots:

    P_sym(t) = (1/k!) sum_pi P(pi . t)

with pi permuting only the k variable modules. The fixed slots each occur once and
cannot exchange. This is what makes the endpoint measure which module was chosen rather
than where it sits, since arrangement at k = 2 is roughly one bit per molecule and was
abandoned as unmeasurable. Summing P_sym over all sequences gives (1/k!) sum_pi 1 = 1,
so it is a normalised density. verify_likelihood.py checks both claims by brute force on
a toy vocabulary before any fold is run.

The unaveraged P is reported alongside as a descriptive figure.
"""
from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from typing import Dict, List, Tuple

import torch
from torch import nn

# Above this many orderings the average is estimated from a sample rather than enumerated.
# 10! is 3.6 million forward passes for a single molecule, which does not finish.
PERMUTATION_CAP = 5040


class AssemblyModel(nn.Module):
    """Decoder-only transformer over module tokens, with slot-type and slot-index embeddings."""

    def __init__(self, n_tokens: int, n_slot_types: int, max_slots: int = 16,
                 width: int = 256, layers: int = 4, heads: int = 4, dropout: float = 0.1,
                 context: int = 0):
        super().__init__()
        self.token = nn.Embedding(n_tokens, width)
        self.slot_type = nn.Embedding(n_slot_types, width)
        self.slot_index = nn.Embedding(max_slots, width)
        self.start = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            dropout=dropout, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, n_tokens)
        self.max_slots = max_slots
        self.context = context

    def forward(self, tokens: torch.Tensor, slot_types: torch.Tensor) -> torch.Tensor:
        """Logits for position j predicting token j, conditioned on tokens < j.

        tokens, slot_types: (B, M). The input at position j carries token j-1 and the
        slot type of position j, so the model is told which slot it is filling without
        being told what fills it.
        """
        B, M = tokens.shape
        prev = torch.cat([self.start.expand(B, 1, -1),
                          self.token(tokens[:, :-1])], dim=1)
        idx = torch.arange(M, device=tokens.device).clamp_max(self.max_slots - 1)
        x = prev + self.slot_type(slot_types) + self.slot_index(idx)[None]
        causal = torch.triu(torch.ones(M, M, device=tokens.device, dtype=torch.bool), 1)
        if self.context:
            # Band the mask so a position sees only the previous `context` modules. Same
            # architecture, capacity and budget; only visible history changes. This is the
            # model-side instrument for the range the model-free estimator already decays
            # over (+0.6244 at d=1, +0.1720 at d=2, +0.0801 at d=3, null by d=4).
            causal |= torch.tril(torch.ones(M, M, device=tokens.device, dtype=torch.bool),
                                 -(self.context + 1))
        return self.head(self.norm(self.body(x, mask=causal)))


def masked_log_probs(logits: torch.Tensor, slot_types: torch.Tensor,
                     slot_vocab_mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax restricted to the vocabulary of each position's slot type.

    slot_vocab_mask: (n_slot_types, n_tokens) boolean, True where that token belongs to
    that slot. Masking before the softmax is what makes each factor a distribution over
    V_{s_j}; masking after would leave the factors unnormalised.
    """
    allowed = slot_vocab_mask[slot_types]
    return logits.masked_fill(~allowed, float("-inf")).log_softmax(-1)


def sequence_log_prob(model: AssemblyModel, tokens: torch.Tensor,
                      slot_types: torch.Tensor, slot_vocab_mask: torch.Tensor) -> torch.Tensor:
    """log P(t | M) for each molecule in the batch, in nats. Excludes the length term."""
    lp = masked_log_probs(model(tokens, slot_types), slot_types, slot_vocab_mask)
    return lp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).sum(-1)


def _unrank(index: int, items: Sequence[int]) -> Tuple[int, ...]:
    """The index-th permutation of items in lexicographic order, by Lehmer code."""
    rest = list(items)
    out = []
    while rest:
        j, index = divmod(index, math.factorial(len(rest) - 1))
        out.append(rest.pop(j))
    return tuple(out)


def variable_permutations(slot_types: Sequence[int], variable_slot: int,
                          cap: int = PERMUTATION_CAP) -> List[Tuple[int, ...]]:
    """Index permutations that reorder only the variable slots, leaving the rest in place.

    k! orderings are enumerated in full while k! <= cap. Above it, cap orderings are
    sampled uniformly without replacement. The generator is seeded on k alone, so the
    real and shuffled arms draw the same orderings for the same layout and the endpoint
    stays a difference between two like-for-like estimates.
    """
    positions = [i for i, s in enumerate(slot_types) if s == variable_slot]
    if len(positions) < 2:
        return [tuple(range(len(slot_types)))]
    n_perm = math.factorial(len(positions))
    if n_perm > cap:
        rng = random.Random(len(positions))
        perms = [_unrank(i, positions) for i in rng.sample(range(n_perm), cap)]
    else:
        perms = itertools.permutations(positions)
    out = []
    for perm in perms:
        order = list(range(len(slot_types)))
        for dst, src in zip(positions, perm):
            order[dst] = src
        out.append(tuple(order))
    return out


def symmetrised_log_prob(model: AssemblyModel, tokens: torch.Tensor,
                         slot_types: torch.Tensor, slot_vocab_mask: torch.Tensor,
                         variable_slot: int, cap: int = PERMUTATION_CAP) -> torch.Tensor:
    """log P_sym = log mean over orderings of the variable slots. One group per batch.

    Every molecule in the batch must share a slot-type layout, which the loader
    guarantees by bucketing on it.

    k reaches 10 on the real corpus, so the sum is capped: above cap orderings it becomes
    logsumexp(sample) - log(cap), a stochastic lower bound on the true log-mean by
    Jensen. Both arms draw the same orderings, so the bias enters each side alike.
    """
    layout = slot_types[0].tolist()
    orders = variable_permutations(layout, variable_slot, cap)
    if len(orders) == 1:
        return sequence_log_prob(model, tokens, slot_types, slot_vocab_mask)
    terms = []
    for order in orders:
        idx = torch.tensor(order, device=tokens.device)
        terms.append(sequence_log_prob(model, tokens[:, idx], slot_types[:, idx],
                                       slot_vocab_mask))
    return torch.logsumexp(torch.stack(terms, 0), 0) - math.log(len(orders))


def length_log_probs(counts: Dict[int, int], alpha: float = 1.0,
                     support: Sequence[int] = None) -> Dict[int, float]:
    """Additively smoothed module-count distribution. Shared between arms, so it cancels.

    Without smoothing a held-out animal carrying an unseen module count would take zero
    probability and infinite cross-entropy.

    The support defaults to the contiguous range spanned by the observed counts, and the
    caller may widen it to cover counts a held-out animal might carry that the training
    animals do not. It must not be widened to lengths the architecture cannot produce:
    mass placed on an unreachable module count is mass the model can never recover, and
    the joint then sums to less than one.
    """
    if support is None:
        support = range(min(counts), max(counts) + 1)
    support = list(support)
    missing = [m for m in counts if m not in support]
    if missing:
        raise ValueError(f"observed module counts outside the support: {sorted(missing)}")
    total = sum(counts.get(m, 0) for m in support) + alpha * len(support)
    return {m: math.log((counts.get(m, 0) + alpha) / total) for m in support}
