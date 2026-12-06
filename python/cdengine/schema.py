"""JSON Schema -> regex (-> DFA).

Supported subset (anything else raises NotImplementedError, never silently loosens):
  type: string | integer | number | boolean | null | object | array (or a list of types)
  string: minLength, maxLength (counted in Unicode code points)
  object: properties (emitted in schema order), required; extra keys are never generated
  array: items (one schema), minItems, maxItems
  enum, const, anyOf, oneOf (treated as anyOf), local $ref to #/$defs/... or
  #/definitions/... (non-recursive)
  annotations (title, description, default, examples, ...) are ignored
additionalProperties is accepted but ignored: objects are closed (only declared keys are ever generated, which
is stricter than JSON Schema's default, and always valid). Not supported: numeric bounds, pattern, format,
recursive $ref (use `compile_schema_grammar`, which builds a context-free grammar), unconstrained values.

Output is compact JSON by default; `whitespace` is a regex inserted around
structural tokens (for example "[ ]?").
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from ._core import Dfa, compile_regex

_ANNOTATIONS = {"title", "description", "default", "examples", "$schema", "$id",
                "$comment", "deprecated", "readOnly", "writeOnly", "$defs", "definitions"}

# Keywords that only apply to one JSON type. In a multi-type schema such as
# {"type": ["string", "null"], "maxLength": 5}, JSON Schema ignores a keyword for the
# types it does not apply to. Keywords outside this table are kept, so unsupported
# ones (minimum, pattern, ...) still raise.
_TYPE_KEYWORDS = {
    "string": {"minLength", "maxLength"},
    "array": {"items", "minItems", "maxItems"},
    "object": {"properties", "required", "additionalProperties"},
}

# Valid UTF-8, excluding '"', '\\' and control characters (JSON string characters).
_UTF8_CHAR = (
    r"[\x20\x21\x23-\x5b\x5d-\x7f]"
    r"|[\xc2-\xdf][\x80-\xbf]"
    r"|\xe0[\xa0-\xbf][\x80-\xbf]"
    r"|[\xe1-\xec\xee\xef][\x80-\xbf]{2}"
    r"|\xed[\x80-\x9f][\x80-\xbf]"
    r"|\xf0[\x90-\xbf][\x80-\xbf]{2}"
    r"|[\xf1-\xf3][\x80-\xbf]{3}"
    r"|\xf4[\x80-\x8f][\x80-\xbf]{2}"
)
# Escapes; \uXXXX excludes surrogates (D800-DFFF) so one escape == one code point.
_ESCAPE = (r'\\["\\/bfnrt]'
           r"|\\u(?:[0-9a-cA-CeEfF][0-9a-fA-F]{3}|[dD][0-7][0-9a-fA-F]{2})")
_STRING_CHAR = f"(?:{_UTF8_CHAR}|{_ESCAPE})"

_INT = r"-?(?:0|[1-9][0-9]*)"
_NUMBER = _INT + r"(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"


def escape_literal(text: str) -> str:
    """Escape text so the regex compiler matches it literally (UTF-8 passthrough)."""
    out = []
    for ch in text:
        o = ord(ch)
        if ch.isascii() and ch.isalnum() or o >= 0x80:
            out.append(ch)
        elif o < 0x20 or o == 0x7F:
            out.append("\\x%02x" % o)
        else:
            out.append("\\" + ch)
    return "".join(out)


def _alt(parts: List[str]) -> str:
    if not parts:
        raise ValueError("empty anyOf/oneOf/type/enum list: the schema accepts nothing")
    return parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"


def _json_type_ok(value: Any, t: str) -> bool:
    """Does a Python value (from json) have JSON-schema type `t`?"""
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or \
            (isinstance(value, float) and value.is_integer())
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "null":
        return value is None
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    return False


def _nonneg_int(schema: Dict[str, Any], key: str, default: Any = 0) -> Any:
    v = schema.get(key, default)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"{key} must be a non-negative integer, got {v!r}")
    return v


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class _Compiler:
    def __init__(self, root: Dict[str, Any], whitespace: str, grammar_mode: bool = False):
        self.root = root
        self.grammar_mode = grammar_mode   # cyclic $ref become marker bytes instead of an error
        self._active: List[str] = []
        self.markers: Dict[str, int] = {}  # $ref -> marker byte (control bytes cannot occur in JSON text)
        self._pending: List[str] = []
        self.ws = whitespace if not whitespace else f"(?:{whitespace})"

    # ------------------------------------------------------------ helpers
    def _literal(self, value: Any) -> str:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("literal contains a lone surrogate, which has no UTF-8 form") from None
        return escape_literal(text)

    def _types_of(self, s: Dict[str, Any]) -> List[str]:
        t = s.get("type")
        if t is None:
            return []
        types = t if isinstance(t, list) else [t]
        if not types:
            raise ValueError("empty type list: the schema accepts nothing")
        return types

    def _values_ok(self, s: Dict[str, Any], values: List[Any]) -> List[Any]:
        """Values that also satisfy `type` (JSON Schema requires both)."""
        types = self._types_of(s)
        return [v for v in values if not types or any(_json_type_ok(v, t) for t in types)]

    def _signature(self, s: Any, depth: int = 0):
        """('values', {canonical json}) or ('types', {type names}) for oneOf disjointness."""
        if depth > 24 or not isinstance(s, dict):
            return None
        if "$ref" in s:
            try:
                return self._signature(self._resolve(s["$ref"]), depth + 1)
            except (ValueError, NotImplementedError):
                return None
        if "const" in s:
            vals = self._values_ok(s, [s["const"]])
            return ("values", {_canon(v) for v in vals}, vals)
        if "enum" in s:
            vals = self._values_ok(s, list(s["enum"]))
            return ("values", {_canon(v) for v in vals}, vals)
        if "type" in s:
            return ("types", set(self._types_of(s)), None)
        return None

    @staticmethod
    def _overlap(a, b) -> bool:
        def type_overlap(x, y):
            return bool(x & y) or ("integer" in x and "number" in y) or ("number" in x and "integer" in y)
        if a[0] == "values" and b[0] == "values":
            return bool(a[1] & b[1])
        if a[0] == "values":
            return any(_json_type_ok(v, t) for v in a[2] for t in b[1])
        if b[0] == "values":
            return any(_json_type_ok(v, t) for v in b[2] for t in a[1])
        return type_overlap(a[1], b[1])

    def _resolve(self, ref: str) -> Any:
        if ref == "#":
            return self.root
        if not ref.startswith("#/"):
            raise NotImplementedError(f"only local $ref is supported, got {ref!r}")
        node: Any = self.root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or part not in node:
                raise ValueError(f"unresolvable $ref {ref!r}")
            node = node[part]
        return node

    _MARKER_BYTES = [b for b in range(1, 32) if b not in (9, 10, 13)]

    def _marker(self, ref: str) -> int:
        if ref not in self.markers:
            if len(self.markers) >= len(self._MARKER_BYTES):
                raise NotImplementedError("too many distinct recursive $ref targets (limit 28)")
            self.markers[ref] = self._MARKER_BYTES[len(self.markers)]
            self._pending.append(ref)
        return self.markers[ref]

    @staticmethod
    def _only(keys, allowed, what):
        extra = set(keys) - set(allowed) - _ANNOTATIONS
        if extra:
            raise NotImplementedError(f"unsupported keyword(s) for {what}: {sorted(extra)}")

    # ------------------------------------------------------------ main
    def compile(self, s: Any, depth: int = 0) -> str:
        if depth > 24:
            raise NotImplementedError(
                "schema too deeply nested or recursive ($ref cycles need a pushdown automaton)")
        if not isinstance(s, dict):
            raise NotImplementedError("boolean/unconstrained schemas are not supported")
        if "$ref" in s:
            self._only(s.keys(), {"$ref"}, "$ref")
            if self.grammar_mode:
                ref = s["$ref"]
                if ref in self._active:
                    return "\\x%02x" % self._marker(ref)
                self._active.append(ref)
                try:
                    return self.compile(self._resolve(ref), depth + 1)
                finally:
                    self._active.pop()
            return self.compile(self._resolve(s["$ref"]), depth + 1)
        if "const" in s:
            self._only(s.keys(), {"const", "type"}, "const")
            vals = self._values_ok(s, [s["const"]])
            if not vals:
                raise ValueError("const does not satisfy the schema's type: it accepts nothing")
            return self._literal(vals[0])
        if "enum" in s:
            self._only(s.keys(), {"enum", "type"}, "enum")
            vals = self._values_ok(s, list(s["enum"]))
            if not vals:
                raise ValueError("no enum value satisfies the schema's type: it accepts nothing")
            return _alt([self._literal(v) for v in vals])
        if "anyOf" in s:
            self._only(s.keys(), {"anyOf"}, "anyOf")
            return _alt([self.compile(x, depth + 1) for x in s["anyOf"]])
        if "oneOf" in s:
            self._only(s.keys(), {"oneOf"}, "oneOf")
            branches = s["oneOf"]
            sigs = [self._signature(b) for b in branches]
            if any(sig is None for sig in sigs) or any(
                    self._overlap(sigs[i], sigs[j])
                    for i in range(len(sigs)) for j in range(i + 1, len(sigs))):
                raise NotImplementedError(
                    "oneOf is only supported when branches are provably disjoint (distinct "
                    "types, or enum/const values); otherwise it would generate values that "
                    "match several branches. Use anyOf if overlap is acceptable.")
            return _alt([self.compile(x, depth + 1) for x in branches])
        t = s.get("type")
        if t is None:
            raise NotImplementedError("schema without a type/enum/const is not supported")
        if isinstance(t, list):
            alts = []
            for x in t:
                foreign = set().union(*(v for k, v in _TYPE_KEYWORDS.items() if k != x))
                sub = {k: v for k, v in s.items() if k not in foreign}
                sub["type"] = x
                alts.append(self.compile(sub, depth + 1))
            return _alt(alts)
        method = getattr(self, f"_t_{t}", None)
        if method is None:
            raise NotImplementedError(f"unsupported type {t!r}")
        return method(s, depth)

    # ------------------------------------------------------------ types
    def _t_string(self, s, depth):
        self._only(s.keys(), {"type", "minLength", "maxLength"}, "string")
        lo, hi = _nonneg_int(s, "minLength"), _nonneg_int(s, "maxLength", None)
        if hi is None:
            quant = "*" if lo == 0 else ("+" if lo == 1 else "{%d,}" % lo)
        else:
            if hi < lo:
                raise ValueError("maxLength < minLength")
            quant = "{%d,%d}" % (lo, hi)
        return '"' + _STRING_CHAR + quant + '"'

    def _t_integer(self, s, depth):
        self._only(s.keys(), {"type"}, "integer")
        return _INT

    def _t_number(self, s, depth):
        self._only(s.keys(), {"type"}, "number")
        return _NUMBER

    def _t_boolean(self, s, depth):
        self._only(s.keys(), {"type"}, "boolean")
        return "(?:true|false)"

    def _t_null(self, s, depth):
        self._only(s.keys(), {"type"}, "null")
        return "null"

    def _t_array(self, s, depth):
        self._only(s.keys(), {"type", "items", "minItems", "maxItems"}, "array")
        if "items" not in s or not isinstance(s["items"], dict):
            raise NotImplementedError("arrays need an `items` schema")
        item = self.compile(s["items"], depth + 1)
        lo, hi = _nonneg_int(s, "minItems"), _nonneg_int(s, "maxItems", None)
        if hi is not None and hi < lo:
            raise ValueError("maxItems < minItems")
        ws, sep = self.ws, f"{self.ws},{self.ws}"
        if hi == 0:
            return r"\[" + ws + r"\]"
        rest_lo = max(lo - 1, 0)
        rest_hi = "" if hi is None else str(hi - 1)
        rest = f"(?:{sep}{item}){{{rest_lo},{rest_hi}}}"
        body = f"{item}{rest}"
        if lo == 0:
            body = f"(?:{body})?"
        return r"\[" + ws + body + ws + r"\]"

    def _t_object(self, s, depth):
        self._only(s.keys(), {"type", "properties", "required", "additionalProperties"}, "object")
        props = s.get("properties", {})
        required = set(s.get("required", []))
        missing = required - set(props)
        if missing:
            raise NotImplementedError(f"required keys without a property schema: {sorted(missing)}")
        if sum(1 for k in props if k not in required) > 16:
            raise NotImplementedError("more than 16 optional properties")
        ws = self.ws
        items = []
        for key, sub in props.items():
            kv = self._literal(key) + ws + ":" + ws + \
                self.compile(sub, depth + 1)
            items.append((key in required, kv))
        sep = f"{ws},{ws}"

        def tail(i: int, started: bool) -> str:
            if i == len(items):
                return ""
            req, kv = items[i]
            if started:
                prefix = sep + kv
                return (f"(?:{prefix})" if req else f"(?:{prefix})?") + tail(i + 1, True)
            if req:
                return kv + tail(i + 1, True)
            return f"(?:{kv}{tail(i + 1, True)}|{tail(i + 1, False)})"

        return r"\{" + ws + tail(0, False) + ws + r"\}"


def schema_to_regex(schema: Dict[str, Any], whitespace: str = "") -> str:
    """Compile a JSON Schema (supported subset) to a regex for `compile_regex`."""
    return _Compiler(schema, whitespace).compile(schema)


def compile_schema(schema: Dict[str, Any], whitespace: str = "", **kwargs) -> Dfa:
    """Compile a JSON Schema straight to a trimmed, minimized DFA."""
    return compile_regex(schema_to_regex(schema, whitespace), **kwargs)


def compile_schema_grammar(schema: Dict[str, Any], whitespace: str = ""):
    """Compile a JSON Schema, including recursive local $ref cycles, to a context-free `Grammar`.

    Cyclic $refs are replaced by marker bytes (control characters, which cannot occur in JSON
    text) while the schema is lowered to regexes; each regex becomes a DFA, and the DFAs are
    stitched into one grammar where a marker edge means "a nested instance of that rule".
    Everything else is exactly the supported subset of `schema_to_regex`.
    """
    from .cfg import Grammar
    if whitespace:
        wdfa = compile_regex(whitespace)
        for st in range(wdfa.num_states()):
            for b, _ in wdfa.edges(st):
                if b < 32 and b not in (9, 10, 13):
                    raise ValueError("whitespace regex may match a control byte that is reserved as a rule marker")
    c = _Compiler(schema, whitespace, grammar_mode=True)
    root_rx = c.compile(schema)
    rules: Dict[int, Dfa] = {}
    while c._pending:
        ref = c._pending.pop()
        c._active = [ref]
        rules[c.markers[ref]] = compile_regex(c.compile(c._resolve(ref)))
    return Grammar.from_dfas(compile_regex(root_rx), rules)
