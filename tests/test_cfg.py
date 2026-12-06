"""Tests for the recursive-grammar (Earley) matcher against independent oracles."""
import json
import random

import numpy as np
import pytest

from cdengine.cfg import Grammar, GrammarError, JSON_GRAMMAR, Matcher


def accepts(g, data: bytes) -> bool:
    m = Matcher(g)
    return m.feed(data) and m.accepting()


def viable(g, data: bytes) -> bool:
    return Matcher(g).feed(data)


PARENS = Grammar('root = "(" root ")" root | "" ;')


def balanced(s):
    d = 0
    for c in s:
        if c not in "()":
            return False
        d += 1 if c == "(" else -1
        if d < 0:
            return False
    return d == 0


def prefix_ok(s):
    d = 0
    for c in s:
        if c not in "()":
            return False
        d += 1 if c == "(" else -1
        if d < 0:
            return False
    return True


def test_balanced_parens_exact_against_python_oracle():
    rng = random.Random(1)
    for _ in range(600):
        s = "".join(rng.choice("()") for _ in range(rng.randint(0, 14)))
        assert accepts(PARENS, s.encode()) == balanced(s), s
        assert viable(PARENS, s.encode()) == prefix_ok(s), s


def test_unbounded_nesting_beyond_any_dfa():
    s = b"(" * 300 + b")" * 300
    assert accepts(PARENS, s)
    assert not accepts(PARENS, s[:-1])


def test_mask_matches_brute_force_on_parens():
    toks = [b"(", b")", b"((", b"()", b")(", b"))", b"(()", b"x", b"()()"]
    rng = random.Random(2)
    for _ in range(80):
        s = "".join(rng.choice("()") for _ in range(rng.randint(0, 10)))
        if not prefix_ok(s):
            continue
        m = Matcher(PARENS)
        assert m.feed(s.encode())
        got = m.mask(toks)
        want = [prefix_ok(s + t.decode()) for t in toks]
        assert list(got) == want, (s, got, want)


def test_nullable_and_left_recursion():
    g = Grammar('root = a b "x" ; a = "a"* ; b = ("b" | "")+ ;')
    for s, ok in [(b"x", True), (b"aabbx", True), (b"bx", True), (b"abax", False), (b"", False)]:
        assert accepts(g, s) == ok, s
    g2 = Grammar('root = root "+" t | t ; t = [0-9] ;')   # left recursive
    assert accepts(g2, b"1+2+3") and not accepts(g2, b"1+")


def test_errors():
    for bad in ['root = foo ;', 'root = "a"', 'root = ( "a" ;', 'x = "a" ;', 'root = [z-a] ;',
                'root = root ;', 'root = "a" ; root = "b" ;']:
        with pytest.raises(GrammarError):
            Grammar(bad)


JSON = Grammar(JSON_GRAMMAR)


def json_ok(data: bytes) -> bool:
    try:
        json.loads(data.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError()))
        return True
    except (ValueError, UnicodeDecodeError):
        return False


def random_json(rng, depth=0):
    r = rng.random()
    if depth > 3 or r < 0.3:
        return rng.choice([None, True, False, rng.randint(-999, 999), rng.random() * 100,
                           "".join(rng.choice('ab "\\\n\té') for _ in range(rng.randint(0, 5)))])
    if r < 0.65:
        return [random_json(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {"k%d" % i: random_json(rng, depth + 1) for i in range(rng.randint(0, 3))}


def test_json_grammar_matches_json_loads():
    rng = random.Random(3)
    n_valid = n_invalid = 0
    for _ in range(400):
        text = json.dumps(random_json(rng), ensure_ascii=rng.random() < 0.5,
                          indent=rng.choice([None, 1]), separators=rng.choice([None, (",", ":")]))
        data = text.encode()
        assert accepts(JSON, data), text
        n_valid += 1
        # mutate: delete / insert / replace one byte; the grammar and json.loads must agree
        for _ in range(3):
            b = bytearray(data)
            if not b:
                continue
            i = rng.randrange(len(b))
            op = rng.choice("dir")
            if op == "d":
                del b[i]
            elif op == "i":
                b.insert(i, rng.choice(b'{}[]",:\\ 0e.-x\n'))
            else:
                b[i] = rng.choice(b'{}[]",:\\ 0e.-x\n')
            mutated = bytes(b)
            try:
                mutated.decode("utf-8")
            except UnicodeDecodeError:
                continue
            assert accepts(JSON, mutated) == json_ok(mutated), mutated
            n_invalid += not json_ok(mutated)
    assert n_valid == 400 and n_invalid > 100   # the mutation test really exercised rejections


def test_json_masks_never_allow_a_dead_end_and_random_walks_finish():
    toks = [b'{', b'}', b'[', b']', b'"', b',', b':', b' ', b'"a"', b'1', b'12', b'-', b'.', b'e',
            b'true', b'nul', b'null', b'\\', b'\\n', b'x', b'\n', b'0'] + [bytes([c]) for c in range(32, 127)]
    rng = random.Random(4)
    for _ in range(40):
        m = Matcher(JSON)
        for step in range(40):
            mask = m.mask(toks)
            allowed = [t for t, a in zip(toks, mask) if a]
            if m.accepting() and (not allowed or rng.random() < 0.15):
                break
            assert allowed, ("dead end", bytes(m.text))   # every viable prefix has a legal continuation
            # brute-force check of the mask itself against a fresh matcher
            for t, a in zip(toks, mask):
                assert a == viable(JSON, bytes(m.text) + t), (bytes(m.text), t)
            assert m.feed(rng.choice(allowed))


def _brute_min_completion(g, prefix, limit=9):
    """Shortest continuation (BFS over the bytes a/b) that makes `prefix` a complete sentence, or None."""
    from cdengine.cfg import Matcher
    frontier = [bytes(prefix)]
    for n in range(limit + 1):
        nxt = []
        for t in frontier:
            m = Matcher(g)
            if not m.feed(t):
                continue
            if m.accepting():
                return len(t) - len(prefix)
            nxt += [t + b"a", t + b"b"]
        frontier = nxt
    return None


def test_min_bytes_to_accept_matches_brute_force():
    import random
    from cdengine.cfg import Grammar, GrammarError, Matcher
    from test_cfg_native import _random_grammar_text
    rng = random.Random(5)
    checked = 0
    for _ in range(120):
        try:
            g = Grammar(_random_grammar_text(rng))
        except GrammarError:
            continue
        for _ in range(8):
            prefix = bytes(rng.choice(b"ab") for _ in range(rng.randint(0, 5)))
            m = Matcher(g)
            if not m.feed(prefix):
                continue
            want = _brute_min_completion(g, prefix)
            if want is None:      # needs more than the BFS limit: skip, not a failure
                continue
            assert m.min_bytes_to_accept() == want, (prefix, g.prods)
            checked += 1
    assert checked > 200
