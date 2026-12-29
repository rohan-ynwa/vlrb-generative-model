"""The shuffle must destroy co-occurrence and nothing else."""
import collections, os, sys
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlrtools.corpus import Corpus, shuffle_corpus, slot_vocab_mask


def toy(n=600, seed=0):
    """Planted dependence: every variable token in a molecule repeats the first."""
    rng = np.random.default_rng(seed)
    staged = {}
    for i in range(n):
        a = 0 if i % 2 else 1
        k = 1 + (i % 3)
        first = int(rng.integers(0, 5))
        toks = [int(rng.integers(0, 3))] + [first] * k + [int(rng.integers(0, 2))]
        M = len(toks)
        layout = tuple([0] + [1] * k + [2])
        g = staged.setdefault(layout, {"tokens": [], "animal": [], "slots": list(layout)})
        g["tokens"].append(toks); g["animal"].append(a)
    groups = {k: {"tokens": np.asarray(g["tokens"], np.int32),
                  "slots": np.asarray(g["slots"], np.int64),
                  "animal": np.asarray(g["animal"], np.int16)}
              for k, g in staged.items()}
    return Corpus(groups, ["LRR1", "LRRv", "CP"], 16, ["A1", "A2"])


def column_counts(c, within=True):
    out = collections.defaultdict(collections.Counter)
    for M, g in c.groups.items():
        for j in range(len(M)):
            for row in range(g["tokens"].shape[0]):
                key = (M, j, int(g["animal"][row]) if within else -1)
                out[key][int(g["tokens"][row, j])] += 1
    return out


def per_animal_tokens(corp):
    d = collections.defaultdict(collections.Counter)
    for g in corp.groups.values():
        for row in range(g["tokens"].shape[0]):
            for t in g["tokens"][row]:
                d[int(g["animal"][row])][int(t)] += 1
    return {k: dict(v) for k, v in d.items()}


def test_shuffle_preserves_every_column_marginal():
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(1))
    assert column_counts(c) == column_counts(s)


def test_shuffle_preserves_lengths_and_layouts():
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(1))
    assert c.length_counts() == s.length_counts()
    assert set(c.groups) == set(s.groups)
    for k in c.groups:
        assert (c.groups[k]["slots"] == s.groups[k]["slots"]).all()


def test_shuffle_preserves_the_vocabulary():
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(1))
    assert (slot_vocab_mask(c) == slot_vocab_mask(s)).all()


def test_shuffle_destroys_co_occurrence():
    """The planted pairing between the two variable slots must not survive."""
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(1))
    def agree(corp):
        pairs = []
        for M, g in corp.groups.items():
            if list(g["slots"]).count(1) >= 2:
                pairs += list(zip(g["tokens"][:, 1], g["tokens"][:, 2]))
        return sum(a == b for a, b in pairs) / len(pairs)
    assert agree(c) == 1.0
    assert agree(s) < 0.6, "shuffle left the planted pairing intact"


def test_within_animal_shuffle_keeps_tokens_in_their_animal():
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(2), within_animal=True)
    assert per_animal_tokens(c) == per_animal_tokens(s)


def test_across_animal_shuffle_moves_tokens_between_animals():
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(3), within_animal=False)
    assert per_animal_tokens(c) != per_animal_tokens(s)


def test_subset_by_animal():
    c = toy()
    assert set(per_animal_tokens(c.subset(["A1"]))) == {0}
    assert set(per_animal_tokens(c.subset(["A1"], exclude=True))) == {1}


def test_batches_share_one_layout():
    c = toy()
    for toks, slots in c.batches(32, np.random.default_rng(0)):
        assert (slots == slots[0]).all()
        assert toks.shape == slots.shape


def test_public_mask_flags_molecules_seen_in_more_than_one_animal():
    """The registered leakage control: a molecule in >1 animal leaves every eval fold."""
    import numpy as np
    shared = [1, 2, 2, 3]
    private = [0, 4, 4, 1]
    layout = (0, 1, 1, 2)
    groups = {layout: {"tokens": np.array([shared, shared, private, private], np.int32),
                       "slots": np.array(layout, np.int64),
                       "animal": np.array([0, 1, 0, 0], np.int16)}}
    c = Corpus(groups, ["LRR1", "LRRv", "CP"], 16, ["A1", "A2"])
    m = c.public_mask()[layout]
    assert m.tolist() == [True, True, False, False], m
    kept = c.drop_public()
    assert len(kept) == 2
    assert (kept.groups[layout]["tokens"] == np.array([private, private])).all()


def test_drop_public_is_a_no_op_when_no_molecule_is_shared():
    import numpy as np
    layout = (0, 1, 2)
    groups = {layout: {"tokens": np.array([[1, 2, 3], [4, 5, 6]], np.int32),
                       "slots": np.array(layout, np.int64),
                       "animal": np.array([0, 1], np.int16)}}
    c = Corpus(groups, ["a", "b", "c"], 10, ["A1", "A2"])
    assert len(c.drop_public()) == 2


def test_corpus_batches_feed_the_model():
    torch = pytest.importorskip("torch")
    from vlrtools.model import AssemblyModel, sequence_log_prob, symmetrised_log_prob
    from vlrtools.corpus import slot_vocab_mask
    c = toy(60)
    model = AssemblyModel(c.n_tokens, len(c.slot_types), width=16, layers=1, heads=2,
                          dropout=0.0).eval()
    mask = torch.as_tensor(slot_vocab_mask(c))
    for toks, slots in c.batches(16):
        t = torch.as_tensor(toks, dtype=torch.long)
        s = torch.as_tensor(slots, dtype=torch.long)
        with torch.no_grad():
            assert sequence_log_prob(model, t, s, mask).shape == (len(toks),)
            assert symmetrised_log_prob(model, t, s, mask, 1).shape == (len(toks),)


def test_shuffle_only_touches_the_named_slot():
    c = toy()
    before = {k: v["tokens"].copy() for k, v in c.groups.items()}
    s = shuffle_corpus(c, np.random.default_rng(0), only=["CP"])
    for layout, g in s.groups.items():
        for j, slot in enumerate(layout):
            if c.slot_types[slot] == "CP":
                continue
            assert (g["tokens"][:, j] == before[layout][:, j]).all()


def test_shuffle_only_still_preserves_the_named_column_marginal():
    c = toy()
    s = shuffle_corpus(c, np.random.default_rng(0), only=["CP"])
    assert column_counts(c) == column_counts(s)


def test_stratified_shuffle_never_moves_a_token_between_strata():
    c = toy()
    # put every token in a stratum equal to its own parity
    strata = {t: t % 2 for g in c.groups.values() for t in g["tokens"].ravel().tolist()}
    s = shuffle_corpus(c, np.random.default_rng(0), strata=strata)
    for layout, g in s.groups.items():
        for j in range(len(layout)):
            before = sorted(c.groups[layout]["tokens"][:, j].tolist())
            after = sorted(g["tokens"][:, j].tolist())
            assert before == after
            for row in range(g["tokens"].shape[0]):
                assert strata[int(g["tokens"][row, j])] == \
                       strata[int(c.groups[layout]["tokens"][row, j])]


def test_build_corpus_drops_the_subspan_slot_then_deduplicates():
    from vlrtools import build_corpus
    per = {
        "a": [(0, "LRR1", 1), (1, "CP", 2), (2, "loop", 9)],
        "b": [(0, "LRR1", 1), (1, "CP", 2), (2, "loop", 8)],   # same once loop is gone
        "c": [(0, "LRR1", 3), (1, "CP", 4), (2, "loop", 9)],
    }
    animal = {"a": "A1", "b": "A1", "c": "A1"}
    kept, stats = build_corpus.build(per, animal, drop_subspan=True, dedup=True)
    assert len(kept) == 2
    assert stats["duplicate_molecules_dropped"] == 1
    assert all(slot != "loop" for _, _, rows in kept for _, slot, _ in rows)


def test_build_corpus_keeps_the_same_molecule_in_a_different_animal():
    from vlrtools import build_corpus
    per = {"a": [(0, "LRR1", 1)], "b": [(0, "LRR1", 1)]}
    kept, _ = build_corpus.build(per, {"a": "A1", "b": "A2"}, drop_subspan=True, dedup=True)
    assert len(kept) == 2
