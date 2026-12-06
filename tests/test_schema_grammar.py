"""Recursive JSON schemas -> grammar. Oracles: jsonschema validation and json.loads."""
import json
import random

import jsonschema
import pytest

from cdengine import compile_schema_grammar
from cdengine.cfg import Matcher, NativeMatcher

TREE = {"$defs": {"node": {"type": "object", "properties": {
            "v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
            "required": ["v", "kids"]}},
        "$ref": "#/$defs/node"}

EXPR = {"$defs": {"e": {"anyOf": [
            {"type": "integer"},
            {"type": "object", "properties": {"op": {"enum": ["+", "*"]},
                                              "l": {"$ref": "#/$defs/e"}, "r": {"$ref": "#/$defs/e"}},
             "required": ["op", "l", "r"]}]}},
        "$ref": "#/$defs/e"}


def random_tree(rng, depth=0):
    kids = [random_tree(rng, depth + 1) for _ in range(rng.randint(0, 2))] if depth < 4 else []
    return {"v": rng.randint(-50, 50), "kids": kids}


def random_expr(rng, depth=0):
    if depth > 3 or rng.random() < 0.3:
        return rng.randint(-9, 99)
    return {"op": rng.choice("+*"), "l": random_expr(rng, depth + 1), "r": random_expr(rng, depth + 1)}


@pytest.mark.parametrize("schema,gen", [(TREE, random_tree), (EXPR, random_expr)])
def test_valid_instances_accepted_and_mutations_agree_with_jsonschema(schema, gen):
    g = compile_schema_grammar(schema)
    rng = random.Random(1)
    rejected = 0
    for _ in range(150):
        data = json.dumps(gen(rng), separators=(",", ":")).encode()
        m = NativeMatcher(g)
        assert m.feed(data) and m.accepting(), data
        for _ in range(3):
            b = bytearray(data)
            i = rng.randrange(len(b))
            b[i] = rng.choice(b'{}[]",:0123456789-+*')
            mut = bytes(b)
            ok = NativeMatcher(g)
            accepted = ok.feed(mut) and ok.accepting()
            try:
                inst = json.loads(mut)
                jsonschema.validate(inst, {**schema})
                expected = True
            except (ValueError, jsonschema.ValidationError):
                expected = False
            # the grammar emits keys in schema order with no whitespace; a mutation that stays valid
            # but reorders keys is the only allowed gap, so require: accepted => valid
            assert (not accepted) or expected, mut
            rejected += not accepted
    assert rejected > 100


def test_python_and_native_agree_on_recursive_grammar():
    g = compile_schema_grammar(TREE)
    data = b'{"v":1,"kids":[{"v":2,"kids":[]},{"v":3,"kids":[{"v":4,"kids":[]}]}]}'
    a, b = Matcher(g), NativeMatcher(g)
    for i in range(len(data)):
        assert a.feed(data[i:i + 1]) and b.feed(data[i:i + 1])
        assert a.accepting() == b.accepting() == (i == len(data) - 1)


def test_unbounded_depth():
    g = compile_schema_grammar(TREE)
    n = 120
    doc = b'{"v":0,"kids":[' * n + b'{"v":1,"kids":[]}' + b"]}" * n
    m = NativeMatcher(g)
    assert m.feed(doc) and m.accepting()
    assert not NativeMatcher(g).feed(doc[:-1] + b"]")   # wrong final closer
    json.loads(doc)


def test_incomplete_is_not_accepting():
    g = compile_schema_grammar(TREE)
    m = NativeMatcher(g)
    assert m.feed(b'{"v":1,"kids":[{"v":2,"kids":[]}') and not m.accepting()
    assert m.feed(b"]}") and m.accepting()


def test_non_recursive_schema_works_too():
    s = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"enum": ["x", "y"]}},
         "required": ["a", "b"]}
    g = compile_schema_grammar(s)
    m = NativeMatcher(g)
    assert m.feed(b'{"a":12,"b":"y"}') and m.accepting()
    assert not NativeMatcher(g).feed(b'{"a":"q"')


def test_plain_regex_compiler_still_rejects_recursion():
    from cdengine import schema_to_regex
    with pytest.raises(NotImplementedError):
        schema_to_regex(TREE)


@pytest.mark.parametrize("schema", [TREE, EXPR])
def test_random_masked_walks_produce_valid_instances(schema):
    """Sample only masked tokens; every walk that reaches an accepting state must satisfy the schema."""
    from cdengine import VocabTrie
    toks = [b'{', b'}', b'[', b']', b',', b':', b'"', b'v', b'kids', b'"v"', b'"kids"', b'"op"', b'"l"',
            b'"r"', b'"+"', b'"*"', b'1', b'23', b'-', b'0'] + [bytes([c]) for c in range(32, 127)]
    trie = VocabTrie(toks)
    g = compile_schema_grammar(schema)
    rng = random.Random(7)
    finished = 0
    for _ in range(60):
        m = NativeMatcher(g)
        out = b""
        for _ in range(150):
            ok = [t for t, a in zip(toks, m.mask(trie)) if a]
            if m.accepting() and (not ok or rng.random() < 0.3):
                break
            assert ok, ("dead end", out)
            t = rng.choice(ok)
            assert m.feed(t)
            out += t
        if m.accepting():
            jsonschema.validate(json.loads(out), schema)
            finished += 1
    assert finished >= 10


def test_root_self_reference_hash_ref():
    s = {"type": "object", "properties": {"n": {"type": "integer"}, "next": {"$ref": "#"}}, "required": ["n"]}
    from cdengine import compile_schema_grammar as c
    g = c(s)
    m = NativeMatcher(g)
    assert m.feed(b'{"n":1,"next":{"n":2,"next":{"n":3}}}') and m.accepting()
    assert not NativeMatcher(g).feed(b'{"n":1,"next":{"n":"x"')


def test_whitespace_regex_cannot_use_marker_bytes():
    with pytest.raises(ValueError):
        compile_schema_grammar(TREE, whitespace="[\\x01 ]*")
    compile_schema_grammar(TREE, whitespace="[ \\n]*")   # ordinary whitespace is fine


def test_huge_literal_is_a_grammar_error():
    from cdengine.cfg import Grammar, GrammarError
    g = Grammar('root = "' + "a" * 70000 + '" ;')
    with pytest.raises(GrammarError):
        NativeMatcher(g)
