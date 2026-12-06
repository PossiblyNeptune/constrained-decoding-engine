"""End-to-end validity: sample random strings the compiled automaton accepts and
check each one with an independent validator (json + jsonschema)."""
import json
import random

import pytest

jsonschema = pytest.importorskip("jsonschema")

import cdengine as cd  # noqa: E402
from cdengine.fuzz import distance_to_accept, random_accepted  # noqa: E402

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 12},
        "age": {"type": "integer"},
        "email": {"type": ["string", "null"], "maxLength": 20},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 5},
                 "minItems": 1, "maxItems": 3},
        "role": {"enum": ["admin", "user", "guest"]},
        "active": {"type": "boolean"},
        "score": {"type": "number"},
    },
    "required": ["name", "age", "tags", "role"],
}

SCHEMAS = {
    "person": PERSON,
    "nested": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "items": {"type": "array", "minItems": 0, "maxItems": 3, "items": {
                "type": "object",
                "properties": {"sku": {"type": "string", "maxLength": 6},
                               "qty": {"type": "integer"}},
                "required": ["sku", "qty"]}},
            "meta": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        },
        "required": ["id", "items"],
    },
    "all_optional": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"},
                       "c": {"type": "null"}},
    },
    "anyof": {"anyOf": [{"type": "integer"}, {"type": "string", "maxLength": 4},
                        {"const": None}]},
    "ref": {
        "$defs": {"pt": {"type": "object", "required": ["x", "y"],
                         "properties": {"x": {"type": "number"}, "y": {"type": "number"}}}},
        "type": "array", "items": {"$ref": "#/$defs/pt"}, "minItems": 1, "maxItems": 2,
    },
    "const": {"const": {"k": [1, 2, "three"]}},
    "oneof_disjoint": {"oneOf": [{"type": "integer"}, {"type": "string", "maxLength": 3},
                                 {"enum": [True, None]}]},
    "type_filters_enum": {"type": "integer", "enum": [1, "a", 2.5, 3]},
    "unicode_enum": {"enum": ["héllo", "日本語", "😀", 'quote"s', "back\\slash"]},
}


@pytest.mark.parametrize("name", sorted(SCHEMAS))
@pytest.mark.parametrize("ws", ["", "[ ]?"])
def test_random_accepted_strings_are_valid(name, ws):
    schema = SCHEMAS[name]
    dfa = cd.compile_schema(schema, whitespace=ws)
    dist = distance_to_accept(dfa)
    rng = random.Random(hash(name) & 0xFFFF)
    for _ in range(300):
        data = random_accepted(dfa, rng, max_len=120, dist=dist)
        text = data.decode("utf-8")           # must be valid UTF-8
        instance = json.loads(text)           # must be valid JSON
        jsonschema.validate(instance, schema)  # must satisfy the schema


def dumps(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False).encode()


def test_known_valid_and_invalid_person():
    dfa = cd.compile_schema(PERSON)
    ok = {"name": "Ann", "age": -3, "tags": ["a", "bc"], "role": "admin"}
    assert cd.accepts(dfa, dumps(ok))
    ok2 = {"name": "Bo", "age": 0, "email": None, "tags": ["z"], "role": "user",
           "active": True, "score": 1.5e-3}
    assert cd.accepts(dfa, dumps(ok2))
    bad = [
        {"name": "", "age": 1, "tags": ["a"], "role": "admin"},                # minLength
        {"name": "x", "age": 1.5, "tags": ["a"], "role": "admin"},             # not integer
        {"name": "x", "age": 1, "tags": [], "role": "admin"},                  # minItems
        {"name": "x", "age": 1, "tags": ["a"] * 4, "role": "admin"},           # maxItems
        {"name": "x", "age": 1, "tags": ["a"], "role": "root"},                # enum
        {"name": "x", "age": 1, "tags": ["a"]},                                # missing required
        {"age": 1, "name": "x", "tags": ["a"], "role": "admin"},               # wrong order
        {"name": "x", "age": 1, "tags": ["a"], "role": "admin", "extra": 1},   # extra key
        {"name": "x", "age": 1, "tags": ["toolong"], "role": "admin"},         # item maxLength
    ]
    for b in bad:
        assert not cd.accepts(dfa, dumps(b)), b


def test_string_length_counts_code_points():
    dfa = cd.compile_schema({"type": "string", "minLength": 2, "maxLength": 2})
    assert cd.accepts(dfa, dumps("é😀"))          # 2 code points, 3 UTF-8 bytes in total 6
    assert cd.accepts(dfa, b'"\\u00e9\\n"')      # escapes count as one character each
    assert not cd.accepts(dfa, dumps("é"))
    assert not cd.accepts(dfa, dumps("abc"))
    assert not cd.accepts(dfa, b'"\\ud83d\\ude00"')  # surrogate escapes are excluded
    assert not cd.accepts(dfa, b'"\xff\xff"')        # invalid UTF-8 never accepted
    assert not cd.accepts(dfa, b'"a\nb"')            # raw control characters are invalid


def test_numbers():
    i = cd.compile_schema({"type": "integer"})
    n = cd.compile_schema({"type": "number"})
    for s in [b"0", b"-0", b"7", b"-12", b"1000000"]:
        assert cd.accepts(i, s) and cd.accepts(n, s)
    for s in [b"01", b"-", b"1.5", b"+1", b""]:
        assert not cd.accepts(i, s)
    for s in [b"1.5", b"-0.25", b"1e5", b"2.5E-3"]:
        assert cd.accepts(n, s)
    for s in [b"1.", b".5", b"1e", b"00.1"]:
        assert not cd.accepts(n, s)


def test_flexible_whitespace():
    dfa = cd.compile_schema({"type": "array", "items": {"type": "integer"}}, whitespace="[ ]?")
    assert cd.accepts(dfa, b"[1,2]")
    assert cd.accepts(dfa, b"[ 1 , 2 ]")
    assert cd.accepts(dfa, b"[ ]")
    assert not cd.accepts(dfa, b"[  1]")


@pytest.mark.parametrize("schema", [
    True,
    {},
    {"type": "integer", "minimum": 0},
    {"type": "string", "pattern": "^a"},
    {"type": "array"},
    {"type": "object", "required": ["x"], "properties": {}},
    {"type": "wat"},
    {"$ref": "http://example.com/x"},
    {"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"},
])
def test_unsupported_schemas_raise(schema):
    with pytest.raises((NotImplementedError, ValueError)):
        cd.schema_to_regex(schema)


def test_enum_and_const_respect_type():
    dfa = cd.compile_schema({"type": "integer", "enum": [1, "a", 2.5, 3]})
    assert cd.accepts(dfa, b"1") and cd.accepts(dfa, b"3")
    assert not cd.accepts(dfa, b'"a"') and not cd.accepts(dfa, b"2.5")
    for bad in ({"type": "string", "const": 5}, {"type": "integer", "enum": ["a", "b"]}):
        with pytest.raises(ValueError):
            cd.schema_to_regex(bad)


def test_oneof_overlapping_branches_raise():
    for bad in ({"oneOf": [{"type": "integer"}, {"type": "number"}]},
                {"oneOf": [{"type": "string"}, {"type": "string", "maxLength": 2}]},
                {"oneOf": [{"enum": [1, 2]}, {"enum": [2, 3]}]},
                {"oneOf": [{"type": "object", "properties": {}}, {"type": "object", "properties": {}}]}):
        with pytest.raises(NotImplementedError):
            cd.schema_to_regex(bad)


@pytest.mark.parametrize("bad", [
    {"anyOf": []}, {"oneOf": []}, {"type": []}, {"enum": []},
    {"const": float("nan")}, {"enum": [float("inf")]},
    {"const": "\ud800"},                                # lone surrogate: no UTF-8 form
    {"type": "object", "properties": {"\ud800": {"type": "integer"}}},
    {"type": "string", "minLength": -1}, {"type": "string", "maxLength": "3"},
    {"type": "array", "items": {"type": "integer"}, "minItems": -1},
    {"type": "array", "items": {"type": "integer"}, "minItems": True},
    {"type": "string", "minLength": 3, "maxLength": 2},
])
def test_invalid_schemas_raise_value_error(bad):
    with pytest.raises(ValueError):
        cd.schema_to_regex(bad)


def test_additional_properties_is_accepted_but_never_generated():
    """Objects are closed: undeclared keys are never produced, whatever additionalProperties says.
    That is stricter than JSON Schema's default, but everything accepted still validates."""
    import jsonschema
    base = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    for extra in (True, False, {"type": "integer"}):
        schema = dict(base, additionalProperties=extra)
        dfa = cd.compile_schema(schema)
        assert cd.accepts(dfa, b'{"a":1}')
        assert not cd.accepts(dfa, b'{"a":1,"b":2}')
        jsonschema.validate(json.loads('{"a":1}'), schema)
