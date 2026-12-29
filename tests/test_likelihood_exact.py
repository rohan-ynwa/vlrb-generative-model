"""Brute-force verification of the likelihood, required before any fold is run.

proposal.tex, appendix: enumerate the full support on a toy problem, confirm the
probabilities sum to one including the length term, and confirm the sampler's empirical
frequencies converge to the model. Both catch the error where a factorisation is written
correctly and implemented with an unnormalised head.
"""
import itertools, math, os, sys
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlrtools.model import (AssemblyModel, sequence_log_prob, symmetrised_log_prob,
                            masked_log_probs, length_log_probs, variable_permutations,
                            PERMUTATION_CAP)

# Toy problem: 3 slot types, the middle one variable and repeatable.
# tokens 0,1 belong to slot 0; tokens 2,3,4 to slot 1 (variable); tokens 5,6 to slot 2.
N_TOK, N_SLOT, VARIABLE = 7, 3, 1
SLOT_OF = [0, 0, 1, 1, 1, 2, 2]


def mask():
    m = torch.zeros(N_SLOT, N_TOK, dtype=torch.bool)
    for t, s in enumerate(SLOT_OF):
        m[s, t] = True
    return m


def model(seed=0):
    torch.manual_seed(seed)
    return AssemblyModel(N_TOK, N_SLOT, max_slots=8, width=32, layers=2, heads=2,
                         dropout=0.0).eval()


def layouts(k):
    return [0] + [VARIABLE] * k + [2]


def enumerate_support(k):
    """Every token sequence consistent with the layout for k variable slots."""
    choices = [[t for t, s in enumerate(SLOT_OF) if s == sl] for sl in layouts(k)]
    return list(itertools.product(*choices))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_conditional_factorisation_sums_to_one(k):
    """Sum over the full support of P(t | M) is 1, so the head is normalised per slot."""
    mo, mk = model(), mask()
    seqs = enumerate_support(k)
    toks = torch.tensor(seqs)
    st = torch.tensor([layouts(k)] * len(seqs))
    with torch.no_grad():
        total = sequence_log_prob(mo, toks, st, mk).exp().sum().item()
    assert abs(total - 1.0) < 1e-5, f"k={k}: support sums to {total}, not 1"


@pytest.mark.parametrize("k", [2, 3])
def test_symmetrised_also_sums_to_one(k):
    """P_sym is a normalised density: averaging over a group preserves the total mass."""
    mo, mk = model(), mask()
    seqs = enumerate_support(k)
    toks = torch.tensor(seqs)
    st = torch.tensor([layouts(k)] * len(seqs))
    with torch.no_grad():
        total = symmetrised_log_prob(mo, toks, st, mk, VARIABLE).exp().sum().item()
    assert abs(total - 1.0) < 1e-5, f"k={k}: P_sym sums to {total}, not 1"


def test_symmetrised_is_permutation_invariant():
    """P_sym must give the same value to a molecule and to its reordering."""
    mo, mk = model(), mask()
    st = torch.tensor([layouts(2)])
    a = torch.tensor([[0, 2, 3, 5]])
    b = torch.tensor([[0, 3, 2, 5]])
    with torch.no_grad():
        pa = symmetrised_log_prob(mo, a, st, mk, VARIABLE).item()
        pb = symmetrised_log_prob(mo, b, st, mk, VARIABLE).item()
    assert abs(pa - pb) < 1e-6, f"{pa} != {pb}; P_sym is not order invariant"


def test_unsymmetrised_is_not_permutation_invariant():
    """The control on the test above: the raw factorisation does depend on order."""
    mo, mk = model(), mask()
    st = torch.tensor([layouts(2)])
    with torch.no_grad():
        pa = sequence_log_prob(mo, torch.tensor([[0, 2, 3, 5]]), st, mk).item()
        pb = sequence_log_prob(mo, torch.tensor([[0, 3, 2, 5]]), st, mk).item()
    assert abs(pa - pb) > 1e-6, "raw P is order invariant, so the symmetry test is vacuous"


def test_full_joint_including_length_sums_to_one():
    """With the length term the model is a distribution over molecules of any size."""
    mo, mk = model(), mask()
    # molecule length is k+2, so the support is exactly 3..5 for k in 1..3
    lp = length_log_probs({3: 10, 4: 50, 5: 20}, alpha=1.0)
    total = 0.0
    for k in (1, 2, 3):
        seqs = enumerate_support(k)
        toks = torch.tensor(seqs)
        st = torch.tensor([layouts(k)] * len(seqs))
        with torch.no_grad():
            total += (sequence_log_prob(mo, toks, st, mk) + lp[k + 2]).exp().sum().item()
    assert abs(total - 1.0) < 1e-5, f"joint sums to {total}, not 1"


def test_head_is_masked_to_the_slot_vocabulary():
    """A slot may never put mass on a token belonging to another slot."""
    mo, mk = model(), mask()
    st = torch.tensor([layouts(2)])
    with torch.no_grad():
        lp = masked_log_probs(mo(torch.tensor([[0, 2, 3, 5]]), st), st, mk)
    for j, sl in enumerate(layouts(2)):
        forbidden = lp[0, j][~mk[sl]]
        assert torch.isinf(forbidden).all(), f"position {j} leaks mass outside slot {sl}"


def test_sampler_matches_the_model():
    """Ancestral sampling converges to P, which catches an unnormalised head."""
    mo, mk = model(), mask()
    k = 2
    seqs = enumerate_support(k)
    st = torch.tensor([layouts(k)] * len(seqs))
    with torch.no_grad():
        want = sequence_log_prob(mo, torch.tensor(seqs), st, mk).exp()
    torch.manual_seed(1)
    n, counts = 40000, torch.zeros(len(seqs))
    index = {s: i for i, s in enumerate(seqs)}
    layout = torch.tensor([layouts(k)] * n)
    draw = torch.zeros(n, len(layouts(k)), dtype=torch.long)
    with torch.no_grad():
        for j in range(len(layouts(k))):
            lp = masked_log_probs(mo(draw, layout), layout, mk)
            draw[:, j] = torch.multinomial(lp[:, j].exp(), 1).squeeze(-1)
    for row in draw.tolist():
        counts[index[tuple(row)]] += 1
    got = counts / n
    assert torch.allclose(got, want, atol=0.01), \
        f"sampler diverges from the model, max gap {(got - want).abs().max():.4f}"


def test_length_support_rejects_unreachable_mass():
    """Widening the support to lengths the architecture cannot emit loses mass."""
    lp = length_log_probs({3: 10, 4: 50, 5: 20}, alpha=1.0)
    assert abs(sum(math.exp(v) for v in lp.values()) - 1.0) < 1e-12
    assert sorted(lp) == [3, 4, 5]
    with pytest.raises(ValueError):
        length_log_probs({3: 10, 9: 1}, alpha=1.0, support=range(3, 6))


def test_variable_permutations_counts():
    assert len(variable_permutations([0, 1, 1, 2], 1)) == 2
    assert len(variable_permutations([0, 1, 1, 1, 2], 1)) == 6
    assert len(variable_permutations([0, 1, 2], 1)) == 1


def test_capped_enumeration_completes_at_k_ten():
    """k reaches 10 on the real corpus, where 10! forward passes never finish."""
    mo, mk = model(), mask()
    k = 10
    st = torch.tensor([layouts(k)])
    toks = torch.tensor([[0, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 5]])
    with torch.no_grad():
        lp = symmetrised_log_prob(mo, toks, st, mk, VARIABLE)
    assert len(variable_permutations(layouts(k), VARIABLE)) == PERMUTATION_CAP
    assert torch.isfinite(lp).all(), "capped symmetrised likelihood is not finite at k=10"


@pytest.mark.parametrize("seq", [(0, 2, 3, 4, 2, 3, 5), (0, 4, 4, 2, 3, 2, 5),
                                 (0, 2, 2, 2, 3, 4, 5)])
def test_capped_estimate_tracks_full_enumeration_at_k_five(seq):
    """Sampling 60 of 120 orderings stays close to the exact order average.

    The gap is not one-sided: logsumexp(sample) - log M is downward biased in
    expectation by Jensen, but a single draw can land either side. 0.25 covers the
    largest deviation measured over 40 k=5 sequences on this toy model.
    """
    mo, mk = model(), mask()
    st = torch.tensor([layouts(5)])
    toks = torch.tensor([list(seq)])
    with torch.no_grad():
        full = symmetrised_log_prob(mo, toks, st, mk, VARIABLE, cap=120).item()
        capped = symmetrised_log_prob(mo, toks, st, mk, VARIABLE, cap=60).item()
    assert abs(capped - full) < 0.25, f"capped {capped} vs full {full}"


def test_both_arms_draw_the_same_orderings():
    """The endpoint is a difference, so the sampled subset must not differ by arm."""
    layout = layouts(9)
    assert variable_permutations(layout, VARIABLE) == variable_permutations(layout, VARIABLE)


def test_banded_context_hides_distant_history():
    import torch
    from vlrtools.model import AssemblyModel
    M = 6
    toks = torch.zeros((1, M), dtype=torch.long)
    slots = torch.zeros((1, M), dtype=torch.long)
    full = AssemblyModel(4, 1, width=16, layers=1, heads=1, dropout=0.0)
    full.eval()
    banded = AssemblyModel(4, 1, width=16, layers=1, heads=1, dropout=0.0, context=1)
    banded.load_state_dict(full.state_dict())
    banded.eval()
    # changing the FIRST token must move the last position's logits for the full model
    # and leave them untouched when only one module of history is visible
    alt = toks.clone(); alt[0, 0] = 3
    with torch.no_grad():
        assert not torch.allclose(full(toks, slots)[0, -1], full(alt, slots)[0, -1])
        assert torch.allclose(banded(toks, slots)[0, -1], banded(alt, slots)[0, -1])
