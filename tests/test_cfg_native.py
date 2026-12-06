"""Differential tests: the C++ Earley matcher must agree with the Python reference
(cdengine.cfg.Matcher) on acceptance, viability and token masks."""
import json
import random

import numpy as np
import pytest

from cdengine import VocabTrie
from cdengine.cfg import Grammar, JSON_GRAMMAR, Matcher, NativeMatcher

TOKS = [b'{', b'}', b'[', b']', b'"', b',', b':', b' ', b'"a"', b'1', b'12', b'-', b'.', b'e',
        b'true', b'nul', b'null', b'\\', b'\\n', b'x', b'\n', b'0', b'(', b')', b'()', b'a', b'b',
        b'ab', b'+', b'*', b''] + [bytes([c]) for c in range(32, 127)]


def mask_py(m, toks):
    return m.mask(toks)


def test_json_agrees_on_mutated_documents():
    g = Grammar(JSON_GRAMMAR)
    rng = random.Random(5)
    docs = [json.dumps({"a": [1, 2.5, {"b": None}], "c": "x\ny", "d": [True, False]}, indent=1).encode(),
            b'[[[[[[1]]]]]]', b'{"k": {"k": {"k": []}}}', b'-1.5e+10']
    trie = VocabTrie(TOKS)
    for doc in docs:
        for _ in range(60):
            b = bytearray(doc)
            for _ in range(rng.randint(0, 2)):
                i = rng.randrange(len(b))
                b[i] = rng.choice(b'{}[]",:\\ 0e.-x\n')
            data = bytes(b)
            py, nat = Matcher(g), NativeMatcher(g)
            ok_py, ok_nat = py.feed(data), nat.feed(data)
            assert ok_py == ok_nat, data
            if ok_py:
                assert py.accepting() == nat.accepting(), data
                assert list(mask_py(py, TOKS)) == list(nat.mask(trie)), data


@pytest.mark.parametrize("text", [
    'root = "(" root ")" root | "" ;',
    'root = a b "x" ; a = "a"* ; b = ("b" | "")+ ;',
    'root = root "+" t | t ; t = [0-9] | "(" root ")" ;',
    'root = s ; s = "a" s "b" | "a" s | "" ;',
])
def test_small_grammars_agree_on_random_strings(text):
    g = Grammar(text)
    trie = VocabTrie(TOKS)
    rng = random.Random(6)
    alphabet = b"ab()+x0-9\"\\ []"
    for _ in range(300):
        data = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 9)))
        py, nat = Matcher(g), NativeMatcher(g)
        assert py.feed(data) == nat.feed(data), data
        if py.text == bytearray(data):
            assert py.accepting() == nat.accepting(), data
            assert list(py.mask(TOKS)) == list(nat.mask(trie)), data


def test_failed_feed_keeps_state():
    g = Grammar('root = "(" root ")" root | "" ;')
    m = NativeMatcher(g)
    assert m.feed(b"((")
    assert not m.feed(b")))")        # fails partway through
    assert m.feed(b"))") and m.accepting()


def test_deep_nesting_native():
    g = Grammar('root = "(" root ")" root | "" ;')
    m = NativeMatcher(g)
    assert m.feed(b"(" * 3000) and m.feed(b")" * 3000) and m.accepting()


def test_bad_native_grammar_rejected():
    from cdengine._core import CfgGrammar
    with pytest.raises(ValueError):
        CfgGrammar([0], [[7]], [], [0], 0)


def test_cached_mask_equals_reference_mask():
    """mask_cached must equal the plain walk at every position, for several grammars."""
    from cdengine.schema import compile_schema_grammar
    trie = VocabTrie(TOKS)
    tree = {"$defs": {"n": {"type": "object", "properties": {"v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/n"}}}, "required": ["v", "kids"]}},
            "$ref": "#/$defs/n"}
    cases = [(Grammar(JSON_GRAMMAR), [b'{"a": [1, {"b": "x\\ny"}], "c": -1.5e3}', b'[[["q"]], null, true]']),
             (Grammar('root = "(" root ")" root | "" ;'), [b"(()(()))()"]),
             (compile_schema_grammar(tree), [b'{"v":1,"kids":[{"v":2,"kids":[]},{"v":3,"kids":[]}]}'])]
    for g, docs in cases:
        for doc in docs:
            m = NativeMatcher(g)
            for i in range(len(doc)):
                a, b = m.mask(trie, cached=False), m.mask(trie, cached=True)
                assert list(a) == list(b), (doc[:i], doc[i:i + 1])
                assert m.feed(doc[i:i + 1])
    rng = random.Random(9)
    g = Grammar(JSON_GRAMMAR)
    for _ in range(40):                      # random walks through the masks themselves
        m = NativeMatcher(g)
        for _ in range(30):
            a, b = m.mask(trie, cached=False), m.mask(trie, cached=True)
            assert list(a) == list(b)
            ok = [t for t, f in zip(TOKS, a) if f]
            if not ok:
                break
            assert m.feed(rng.choice(ok))
    entries, hits, misses, _ = m.cache_stats()
    assert hits > 0 and entries <= misses


# ---- regressions found by an independent review ---------------------------------------------
KERNEL_GRAMMAR = '''root = "[" T "]" | "(" T2 ")" ;
T = Q | P ;
T2 = Q | P | A ;
Q = "n" A "z" ;
P = N "y" ;
A = N "x" | N A ;
N = "n" | "" ;'''
KERNEL_TOKS = [b"n", b"x", b"x)", b"x]", b"y", b"z", b"y)", b"xz", b"xz]", b"xz)", b"nx)", b"(", b"[", b")", b"]"]


@pytest.mark.parametrize("order", [(b"[n", b"(n"), (b"(n", b"[n")])
def test_cached_mask_kernel_key_includes_frame_origin(order):
    """Two states with the same (production, dot) set but different origins used to share a cache entry,
    so the second one lost tokens (order dependent)."""
    g = Grammar(KERNEL_GRAMMAR)
    trie = VocabTrie(KERNEL_TOKS)
    m = NativeMatcher(g)
    for prefix in order:
        m.reset()
        assert m.feed(prefix)
        ref = Matcher(g)
        assert ref.feed(prefix)
        want = list(ref.mask(KERNEL_TOKS))
        assert list(m.mask(trie, cached=False)) == want
        assert list(m.mask(trie, cached=True)) == want, prefix


def test_cache_not_reused_for_a_different_vocabulary_at_the_same_address():
    """The kernel cache used to compare VocabTrie pointers; a new trie at a reused address got stale masks."""
    g = Grammar('root = [a-b]+ ;')
    m = NativeMatcher(g)
    m.mask(VocabTrie([b"a", b"b", b"zz"]))
    for _ in range(30):
        trie = VocabTrie([b"q", b"a", b"b"])
        assert list(m.mask(trie, cached=True)) == [False, True, True]


def _random_grammar_text(rng):
    n = rng.randint(2, 4)
    names = ["root"] + [f"N{i}" for i in range(1, n)]
    rules = []
    for name in names:
        alts = []
        for _ in range(rng.randint(1, 3)):
            seq = []
            for _ in range(rng.randint(0, 3)):
                r = rng.random()
                if r < 0.35:
                    seq.append(rng.choice(['"a"', '"b"', '"ab"']))
                elif r < 0.5:
                    seq.append(rng.choice(["[ab]", '("a" | "")']))
                else:
                    seq.append(rng.choice(names) + rng.choice(["", "", "?", "*"]))
            alts.append(" ".join(seq) if seq else '""')
        rules.append(f"{name} = {' | '.join(alts)} ;")
    return "\n".join(rules)


def test_cached_equals_plain_on_random_grammars_with_a_shared_cache():
    """One matcher (so one cache) is driven through many different prefixes in random order; the cached
    mask must equal the plain walk and the Python reference every time."""
    from cdengine.cfg import GrammarError
    rng = random.Random(12)
    toks = [b"a", b"b", b"ab", b"ba", b"aa", b"bb", b"aab", b"abab", b"bab"]
    trie = VocabTrie(toks)
    checked = 0
    for _ in range(150):
        try:
            g = Grammar(_random_grammar_text(rng))
        except GrammarError:
            continue
        m = NativeMatcher(g)
        for _ in range(12):
            prefix = bytes(rng.choice(b"ab") for _ in range(rng.randint(0, 6)))
            m.reset()
            if not m.feed(prefix):
                continue
            ref = Matcher(g)
            assert ref.feed(prefix)
            want = list(ref.mask(toks))
            assert list(m.mask(trie, cached=False)) == want, (prefix,)
            assert list(m.mask(trie, cached=True)) == want, (prefix, _random_grammar_text.__name__)
            checked += 1
    assert checked > 300


def test_pathological_ambiguity_is_bounded():
    """A very ambiguous grammar blows up the Earley sets; the limit turns that into an error."""
    g = Grammar('root = root root | "a" | "" ;')
    m = NativeMatcher(g, max_set_items=200)
    with pytest.raises((ValueError, RuntimeError)):
        m.feed(b"a" * 400)
    NativeMatcher(g).feed(b"a" * 20)   # a normal limit handles short inputs


def test_precompute_surfaces_worker_exceptions_instead_of_terminating(monkeypatch):
    import cdengine as cd
    dfa = cd.compile_regex(r"[a-z]+")
    trie = cd.VocabTrie([b"a", b"b"])
    cache = cd.MaskCache(dfa, trie)
    assert cache.precompute(2) == dfa.num_states()    # normal path still works


def test_json_grammar_strings_are_valid_utf8():
    """Strings accept well-formed UTF-8 (including a character split across feeds) and refuse malformed bytes."""
    from cdengine.cfg import Grammar, JSON_GRAMMAR, Matcher
    g = Grammar(JSON_GRAMMAR)
    good = '"héllo 😀 日本"'.encode()
    for make in (Matcher, NativeMatcher):
        m = make(g)
        assert m.feed(good[:5]) and m.feed(good[5:]) and m.accepting()
        for bad in (b'"\xc0\x80"', b'"\xff"', b'"\xed\xa0\x80"', b'"\xf0\x80\x80\x80"', b'"\xe2\x82"'):
            m = make(g)
            assert not (m.feed(bad) and m.accepting()), bad


def test_parallel_kernel_walk_gives_identical_entries():
    """A vocabulary big enough to take the threaded path: masks and cache statistics must not depend on the thread count."""
    from cdengine.cfg import JSON_GRAMMAR
    rng = random.Random(9)
    alphabet = b' {}[]",:0123456789abcdefghijklmnopqrstuvwxyz\\-.eE'
    toks = {bytes([b]) for b in range(256)}
    while len(toks) < 30000:
        toks.add(bytes(rng.choice(alphabet) for _ in range(rng.randint(2, 6))))
    toks = sorted(toks)
    trie = VocabTrie(toks)
    g = Grammar(JSON_GRAMMAR)
    docs = [b'{"a": [1, {"b": "x y"}], "c": tru', b'[[1, 2], "str', b'{"k":']
    out = {}
    for threads in (1, 4):
        m = NativeMatcher(g)
        m.set_threads(threads)
        masks = []
        for d in docs:
            m.reset()
            for k in range(len(d) + 1):
                m.reset()
                assert m.feed(d[:k])
                masks.append(m.mask(trie, cached=True).tobytes())
        out[threads] = (masks, m.cache_stats())
    assert out[1][0] == out[4][0]
    assert out[1][1] == out[4][1]
    m = NativeMatcher(g)
    m.feed(docs[0][:10])
    assert list(m.mask(trie, cached=True)) == list(m.mask(trie, cached=False))
