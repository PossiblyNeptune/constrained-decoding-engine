import random

import numpy as np

import cdengine as cd


def digits_dfa():
    d = cd.Dfa()
    s0, s1 = d.add_state(False), d.add_state(True)
    d.add_range(s0, ord("0"), ord("9"), s1)
    d.add_range(s1, ord("0"), ord("9"), s1)
    d.set_start(s0)
    return d


def test_mask_matches_expected():
    dfa = digits_dfa()
    vocab = [b"1", b"12", b"a", b"1a", b"", b"999"]
    trie = cd.VocabTrie(vocab)
    allowed = cd.mask_to_bool(cd.trie_mask(dfa, dfa.start(), trie), len(vocab))
    assert allowed.tolist() == [True, True, False, False, False, True]


def test_trie_equals_naive_random():
    rng = random.Random(0)
    dfa = digits_dfa()
    alphabet = b"0123456789ab"
    for _ in range(50):
        vocab = [bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 5)))
                 for _ in range(rng.randint(1, 150))]
        trie = cd.VocabTrie(vocab)
        for s in range(dfa.num_states()):
            assert cd.naive_mask(dfa, s, trie) == cd.trie_mask(dfa, s, trie)
            assert cd.naive_mask(dfa, s, trie) == cd.trie_mask_tree(dfa, s, trie)


def test_apply_mask():
    dfa = digits_dfa()
    trie = cd.VocabTrie([b"1", b"a"])
    logits = np.array([0.5, 2.0])
    out = cd.apply_mask(logits, cd.trie_mask(dfa, dfa.start(), trie))
    assert out[0] == 0.5 and out[1] == -np.inf


def test_precompute_equals_lazy_masks():
    import random
    import cdengine as cd
    rng = random.Random(3)
    toks = [bytes(rng.randrange(97, 123) for _ in range(rng.randint(1, 5))) for _ in range(400)] + [b"a", b"b", b"ab"]
    trie = cd.VocabTrie(toks)
    dfa = cd.compile_regex(r"(ab|[a-e]{2,6}|x[a-z]*y)+z?")
    lazy, eager = cd.MaskCache(dfa, trie), cd.MaskCache(dfa, trie)
    for threads in (1, 4):
        eager.clear()
        assert eager.precompute(threads) == dfa.num_states()
        assert eager.cached_states() == dfa.num_states()
        assert eager.precompute(threads) == 0               # nothing left to do
        for s in range(dfa.num_states()):
            assert bytes(lazy.get(s)) == bytes(eager.get(s))
