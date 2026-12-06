"""Oracle tests: compare the C++ regex compiler with the `regex` library.

For a random pattern P and string s over a tiny alphabet:
  * accepts(dfa, s)            == fullmatch(P, s)
  * state after s is alive      == fullmatch(P, s, partial=True)   (s is a prefix of
                                   some matching string)
"""
import itertools
import random

import pytest

regex = pytest.importorskip("regex")

import cdengine as cd  # noqa: E402

ALPHABET = "abc"


def gen_regex(rng: random.Random, depth: int = 0) -> str:
    r = rng.random()
    if depth >= 3 or r < 0.30:
        return rng.choice(["a", "b", "c", "[ab]", "[^a]", "[a-c]", ".", "\\w", "\\d"])
    if r < 0.50:
        return gen_regex(rng, depth + 1) + gen_regex(rng, depth + 1)
    if r < 0.65:
        return "(?:" + gen_regex(rng, depth + 1) + "|" + gen_regex(rng, depth + 1) + ")"
    atom = "(?:" + gen_regex(rng, depth + 1) + ")"
    q = rng.choice(["*", "+", "?", "{2}", "{1,2}", "{0,2}", "{2,}"])
    lazy = rng.choice(["", "", "?"])  # lazy and greedy accept the same language here
    return atom + q + lazy


def all_strings(max_len: int):
    for n in range(max_len + 1):
        for t in itertools.product(ALPHABET + "1", repeat=n):
            yield "".join(t)


@pytest.mark.parametrize("seed", range(60))
def test_matches_oracle(seed):
    rng = random.Random(seed)
    pattern = gen_regex(rng)
    dfa = cd.compile_regex(pattern)
    unmin = cd.compile_regex(pattern, minimize=False)
    rx = regex.compile(pattern, flags=regex.ASCII)
    for s in all_strings(4):
        b = s.encode()
        full = rx.fullmatch(s) is not None
        assert cd.accepts(dfa, b) == full, (pattern, s)
        assert cd.accepts(unmin, b) == full, (pattern, s, "unminimized")
        viable = rx.fullmatch(s, partial=True) is not None
        state = cd.advance(dfa, dfa.start(), b)
        assert (state >= 0) == viable, (pattern, s, "viability")
    assert dfa.num_states() <= unmin.num_states()


@pytest.mark.parametrize("seed", range(20))
def test_trie_mask_matches_brute_force(seed):
    """Token t is allowed in the state reached after `prefix` iff prefix+t is still
    a viable prefix of the language (per the oracle)."""
    rng = random.Random(1000 + seed)
    pattern = gen_regex(rng)
    dfa = cd.compile_regex(pattern)
    rx = regex.compile(pattern, flags=regex.ASCII)
    vocab = sorted({"".join(rng.choice(ALPHABET + "1") for _ in range(rng.randint(1, 3)))
                    for _ in range(40)})
    vocab_b = [v.encode() for v in vocab]
    trie = cd.VocabTrie(vocab_b)
    for prefix in all_strings(3):
        state = cd.advance(dfa, dfa.start(), prefix.encode())
        if state < 0:
            continue
        allowed = cd.mask_to_bool(cd.trie_mask(dfa, state, trie), len(vocab))
        assert allowed.tolist() == cd.mask_to_bool(cd.naive_mask(dfa, state, trie), len(vocab)).tolist()
        for tok, ok in zip(vocab, allowed):
            expected = rx.fullmatch(prefix + tok, partial=True) is not None
            assert bool(ok) == expected, (pattern, prefix, tok)


@pytest.mark.parametrize("bad", ["(", ")", "[a", "*a", "^a", "a$", "\\1", "\\b", "(?=a)",
                                 "a{3,2}", "a{5000}"])
def test_errors_are_value_errors(bad):
    with pytest.raises(ValueError):
        cd.compile_regex(bad)


def test_utf8_literal_quantifier():
    dfa = cd.compile_regex("é+")
    assert cd.accepts(dfa, "é".encode())
    assert cd.accepts(dfa, "éé".encode())
    assert not cd.accepts(dfa, "é".encode()[:1])


def moore_state_count(dfa) -> int:
    """Reference minimizer (slow Moore refinement) to check we really reach the minimum."""
    n = dfa.num_states()
    edges = [dict(dfa.edges(s)) for s in range(n)]
    part = [1 if dfa.accepting(s) else 0 for s in range(n)]
    while True:
        sig = {}
        new = []
        for s in range(n):
            key = (part[s], tuple(sorted((b, part[t]) for b, t in edges[s].items())))
            new.append(sig.setdefault(key, len(sig)))
        if len(sig) == len(set(part)):
            return len(sig)
        part = new


@pytest.mark.parametrize("seed", range(40))
def test_minimization_is_minimal(seed):
    pattern = gen_regex(random.Random(5000 + seed))
    unmin = cd.compile_regex(pattern, minimize=False)
    dfa = cd.compile_regex(pattern)
    assert dfa.num_states() == moore_state_count(unmin), pattern


@pytest.mark.parametrize("pattern,yes,no", [
    ("a+?", [b"a", b"aa"], [b""]),
    ("a{3}?", [b"aaa"], [b"", b"a", b"aaaa"]),
    ("a{1,2}?", [b"a", b"aa"], [b"", b"aaa"]),
    ("a*?", [b"", b"aaa"], [b"b"]),
])
def test_lazy_quantifiers_same_language(pattern, yes, no):
    dfa = cd.compile_regex(pattern)
    assert all(cd.accepts(dfa, s) for s in yes)
    assert not any(cd.accepts(dfa, s) for s in no)


def test_out_of_range_states_are_dead_not_crashes():
    d = cd.Dfa()                                  # empty automaton
    assert cd.accepts(d, b"") is False
    assert d.step(0, 97) == -1 and d.accepting(5) is False
    dfa = cd.compile_regex("ab")
    for bad in (-1, 10**5, 2**31 - 1):
        assert dfa.step(bad, 97) == -1
        assert dfa.accepting(bad) is False
        assert cd.advance(dfa, bad, b"a") == -1
        trie = cd.VocabTrie([b"a", b"ab"])
        assert cd.trie_mask(dfa, bad, trie) == cd.naive_mask(dfa, bad, trie)
        assert not cd.mask_to_bool(cd.trie_mask(dfa, bad, trie), 2).any()


def test_mask_cache_rejects_states_added_after_construction():
    d = cd.Dfa()
    d.add_state(True)
    trie = cd.VocabTrie([b"a"])
    cache = cd.MaskCache(d, trie)
    for _ in range(2000):
        d.add_state(False)
    with pytest.raises(IndexError):
        cache.get(1500)


def test_minimization_scales_and_budgets_hold():
    import time
    t0 = time.time()
    assert cd.compile_regex("([ab]{500}){20}").num_states() == 10001
    assert time.time() - t0 < 5.0
    with pytest.raises(ValueError):
        cd.compile_regex(r"(\w+\s*){1000}")      # blows the memory budget: must fail cleanly
    with pytest.raises(ValueError):
        cd.compile_regex("(a|b)*a(a|b){20}")     # exceeds the DFA state limit


def test_huge_number_that_is_not_a_quantifier_is_literal():
    dfa = cd.compile_regex("a{99999999999x")
    assert cd.accepts(dfa, b"a{99999999999x")
    with pytest.raises(ValueError):
        cd.compile_regex("a{99999999999}")
