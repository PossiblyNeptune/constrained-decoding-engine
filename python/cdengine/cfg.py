"""Recursive (context-free) grammars: a reference Earley matcher with token masks.

This is a REFERENCE implementation in pure Python, written for correctness, not speed. It handles
what the DFA engine cannot: unbounded nesting (balanced brackets, JSON of any depth).

Grammar syntax (EBNF over bytes), one rule per `name = alternatives ;`:
    root   = value ;
    value  = "null" | "true" | num | "[" ws (value ws ("," ws value ws)*)? "]" ;
    num    = "-"? [0-9]+ ;
  "text"      literal (UTF-8 encoded; escapes \\n \\t \\r \\" \\\\ \\xHH = raw byte)
  /regex/     a regular sub-language (compiled to a DFA and inlined; write \\/ for a slash)
  [a-z0-9_]   byte class, [^...] negated, escapes as above plus \\]
  ( ... )     group;   x* x+ x?   repetition;   |  alternation
Semantics: the whole input must derive `root` (full match). A mask allows a token iff the
prefix plus the token is still a prefix of some string in the language (viable prefix).

Algorithm: Earley recognizer with the Aycock-Horspool nullable fix. Unproductive nonterminals
are pruned first, so "item set not empty" is exactly "prefix is viable". Token masks walk a
trie of the vocabulary, extending the chart one byte at a time and backtracking.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_ESC = {"n": 10, "t": 9, "r": 13, '"': 34, "\\": 92, "]": 93, "[": 91, "-": 45, "^": 94}


class GrammarError(ValueError):
    pass


# --------------------------------------------------------------------------- parsing
class _Parser:
    def __init__(self, text: str):
        self.s = text
        self.i = 0
        self.rules: Dict[str, object] = {}
        self.order: List[str] = []

    def err(self, msg):
        line = self.s.count("\n", 0, self.i) + 1
        raise GrammarError(f"line {line}: {msg}")

    def ws(self):
        while self.i < len(self.s):
            c = self.s[self.i]
            if c in " \t\r\n":
                self.i += 1
            elif c == "#":
                while self.i < len(self.s) and self.s[self.i] != "\n":
                    self.i += 1
            else:
                break

    def name(self) -> Optional[str]:
        j = self.i
        while j < len(self.s) and (self.s[j].isalnum() or self.s[j] in "_"):
            j += 1
        if j == self.i:
            return None
        n = self.s[self.i:j]
        self.i = j
        return n

    def parse(self):
        self.ws()
        while self.i < len(self.s):
            n = self.name()
            if n is None:
                self.err("expected a rule name")
            self.ws()
            if self.s[self.i:self.i + 1] != "=":
                self.err("expected '='")
            self.i += 1
            if n in self.rules:
                self.err(f"rule {n!r} defined twice")
            self.rules[n] = self.alts()
            self.order.append(n)
            self.ws()
            if self.s[self.i:self.i + 1] != ";":
                self.err("expected ';' at end of rule")
            self.i += 1
            self.ws()
        return self.rules

    def alts(self):
        seqs = [self.seq()]
        self.ws()
        while self.s[self.i:self.i + 1] == "|":
            self.i += 1
            seqs.append(self.seq())
            self.ws()
        return ("alt", seqs)

    def seq(self):
        items = []
        while True:
            self.ws()
            c = self.s[self.i:self.i + 1]
            if c in ("", "|", ";", ")"):
                return ("seq", items)
            items.append(self.item())

    def item(self):
        a = self.atom()
        while self.s[self.i:self.i + 1] in ("*", "+", "?") and self.i < len(self.s):
            a = ({"*": "star", "+": "plus", "?": "opt"}[self.s[self.i]], a)
            self.i += 1
        return a

    def byte_escape(self) -> int:
        c = self.s[self.i]
        self.i += 1
        if c == "x":
            h = self.s[self.i:self.i + 2]
            if len(h) != 2 or any(ch not in "0123456789abcdefABCDEF" for ch in h):
                self.err("bad \\x escape")
            self.i += 2
            return int(h, 16)
        if c in _ESC:
            return _ESC[c]
        self.err(f"unknown escape \\{c}")

    def atom(self):
        c = self.s[self.i:self.i + 1]
        if c == '"':
            self.i += 1
            out = bytearray()
            while True:
                if self.i >= len(self.s):
                    self.err("unterminated literal")
                ch = self.s[self.i]
                if ch == '"':
                    self.i += 1
                    break
                if ch == "\\":
                    self.i += 1
                    out.append(self.byte_escape())
                else:
                    out += ch.encode("utf-8")
                    self.i += 1
            return ("lit", bytes(out))
        if c == "/":
            self.i += 1
            out = []
            while True:
                if self.i >= len(self.s):
                    self.err("unterminated /regex/")
                ch = self.s[self.i]
                if ch == "/":
                    self.i += 1
                    break
                if ch == "\\" and self.s[self.i + 1:self.i + 2] == "/":
                    out.append("/")
                    self.i += 2
                    continue
                if ch == "\\":
                    out.append(self.s[self.i:self.i + 2])
                    self.i += 2
                    continue
                out.append(ch)
                self.i += 1
            return ("re", "".join(out))
        if c == "[":
            self.i += 1
            neg = self.s[self.i:self.i + 1] == "^"
            if neg:
                self.i += 1
            members: Set[int] = set()
            first = True
            while True:
                if self.i >= len(self.s):
                    self.err("unterminated class")
                ch = self.s[self.i]
                if ch == "]" and not first:
                    self.i += 1
                    break
                first = False
                lo = self.class_byte()
                if self.s[self.i:self.i + 1] == "-" and self.s[self.i + 1:self.i + 2] not in ("]", ""):
                    self.i += 1
                    hi = self.class_byte()
                    if hi < lo:
                        self.err("reversed range")
                    members.update(range(lo, hi + 1))
                else:
                    members.add(lo)
            if neg:
                members = set(range(256)) - members
            if not members:
                self.err("empty class")
            return ("cls", frozenset(members))
        if c == "(":
            self.i += 1
            a = self.alts()
            self.ws()
            if self.s[self.i:self.i + 1] != ")":
                self.err("expected ')'")
            self.i += 1
            return a
        n = self.name()
        if n is None:
            self.err(f"unexpected {c!r}")
        return ("ref", n)

    def class_byte(self) -> int:
        ch = self.s[self.i]
        self.i += 1
        if ch == "\\":
            return self.byte_escape()
        b = ch.encode("utf-8")
        if len(b) != 1:
            self.err("non-ASCII in class: use \\xHH bytes")
        return b[0]


# --------------------------------------------------------------------------- grammar
class Grammar:
    """Compiled BNF over bytes. Symbols: ints >= 0 are nonterminals, negative ints index `classes`."""

    def __init__(self, text: str, start: str = "root", max_productions: int = 100000):
        rules = _Parser(text).parse()
        if start not in rules:
            raise GrammarError(f"start rule {start!r} not defined")
        self.classes: List[frozenset] = []
        self._class_id: Dict[frozenset, int] = {}
        self.prods: List[Tuple[int, Tuple[int, ...]]] = []
        self.names: List[str] = []
        ids: Dict[str, int] = {}
        for n in rules:
            ids[n] = len(self.names)
            self.names.append(n)
        self._ids = ids
        self._max = max_productions

        def new_nt(label):
            self.names.append(label)
            return len(self.names) - 1

        def term(members):
            k = self._class_id.get(members)
            if k is None:
                self.classes.append(members)
                k = -len(self.classes)
                self._class_id[members] = k
            return k

        def lower(node) -> List[Tuple[int, ...]]:
            """Returns alternatives (each a tuple of symbols) for `node`."""
            kind = node[0]
            if kind == "alt":
                out = []
                for sq in node[1]:
                    out.extend(lower(sq))
                return out
            if kind == "seq":
                alts: List[Tuple[int, ...]] = [()]
                for it in node[1]:
                    sym = symbol(it)
                    alts = [a + (sym,) for a in alts] if not isinstance(sym, list) else \
                        [a + s for a in alts for s in sym]
                return alts
            return [(symbol(node),)]

        def symbol(node):
            kind = node[0]
            if kind == "ref":
                if node[1] not in ids:
                    raise GrammarError(f"undefined rule {node[1]!r}")
                return ids[node[1]]
            if kind == "lit":
                if not node[1]:
                    return [()]   # empty literal: one empty sequence
                return [tuple(term(frozenset([b])) for b in node[1])]
            if kind == "cls":
                return term(node[1])
            if kind == "re":
                from ._core import compile_regex
                try:
                    d = compile_regex(node[1])
                except Exception as e:  # noqa: BLE001  (surface regex errors as grammar errors)
                    raise GrammarError(f"bad /regex/ {node[1]!r}: {e}") from None
                first = len(self.names)
                for st in range(d.num_states()):
                    new_nt(f"re_s{st}")
                for st in range(d.num_states()):
                    if d.accepting(st):
                        self.prods.append((first + st, ()))
                    by_t: Dict[int, set] = {}
                    for b, t in d.edges(st):
                        by_t.setdefault(t, set()).add(b)
                    for t, bs in by_t.items():
                        self.prods.append((first + st, (term(frozenset(bs)), first + t)))
                return first + d.start()
            if kind in ("alt", "seq"):
                nt = new_nt("group")
                for a in lower(node):
                    self.prods.append((nt, a))
                return nt
            inner = symbol(node[1])
            inner = inner if not isinstance(inner, list) else _wrap(inner)
            nt = new_nt(kind)
            if kind == "star":      # N = N X | eps
                self.prods.append((nt, ()))
                self.prods.append((nt, (nt, inner)))
            elif kind == "plus":    # N = N X | X
                self.prods.append((nt, (inner,)))
                self.prods.append((nt, (nt, inner)))
            else:                   # opt
                self.prods.append((nt, ()))
                self.prods.append((nt, (inner,)))
            return nt

        def _wrap(seqs):
            nt = new_nt("lit")
            for s in seqs:
                self.prods.append((nt, s))
            return nt

        for n in rules:
            for a in lower(rules[n]):
                self.prods.append((ids[n], a))
            if len(self.prods) > max_productions:
                raise GrammarError("grammar too large")
        self.start = ids[start]
        self._prune()

    @classmethod
    def from_dfas(cls, root, rules: Dict[int, object]) -> "Grammar":
        """Stitch DFAs into one grammar. `rules` maps a marker byte to the DFA of that rule's body;
        an edge on a marker byte means "a nested instance of that rule" (it is not a terminal).
        Each DFA state becomes a nonterminal (right-linear productions), so the grammar is exactly
        the regular language of each body with the markers substituted."""
        g = cls.__new__(cls)
        g.classes, g._class_id, g.prods, g.names = [], {}, [], []
        dfas = [root] + list(rules.values())
        base = {}
        for i, d in enumerate(dfas):
            base[i] = len(g.names)
            for s in range(d.num_states()):
                g.names.append(f"dfa{i}_s{s}")
        marker_nt = {m: base[i + 1] + d.start() for i, (m, d) in enumerate(rules.items())}

        def term(members):
            k = g._class_id.get(members)
            if k is None:
                g.classes.append(members)
                k = -len(g.classes)
                g._class_id[members] = k
            return k

        for i, d in enumerate(dfas):
            for s in range(d.num_states()):
                lhs = base[i] + s
                if d.accepting(s):
                    g.prods.append((lhs, ()))
                by_target: Dict[int, set] = {}
                for b, t in d.edges(s):
                    if b in marker_nt:
                        g.prods.append((lhs, (marker_nt[b], base[i] + t)))
                    else:
                        by_target.setdefault(t, set()).add(b)
                for t, bs in by_target.items():
                    g.prods.append((lhs, (term(frozenset(bs)), base[i] + t)))
        g.start = base[0] + root.start()
        g._prune()
        return g

    def _prune(self):
        n = len(self.names)
        productive = [False] * n
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.prods:
                if not productive[lhs] and all(s < 0 or productive[s] for s in rhs):
                    productive[lhs] = True
                    changed = True
        if not productive[self.start]:
            raise GrammarError("start rule derives no strings")
        self.prods = [(l, r) for l, r in self.prods if productive[l] and all(s < 0 or productive[s] for s in r)]
        nullable = [False] * n
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.prods:
                if not nullable[lhs] and all(s >= 0 and nullable[s] for s in rhs):
                    nullable[lhs] = True
                    changed = True
        self.nullable = nullable
        self.by_lhs: List[List[int]] = [[] for _ in range(n)]
        for k, (lhs, _) in enumerate(self.prods):
            self.by_lhs[lhs].append(k)
        # shortest string (in bytes) each nonterminal derives; every nonterminal left after pruning is productive
        INF = float("inf")
        nt_min = [INF] * n
        changed = True
        while changed:
            changed = False
            for lhs, rhs in self.prods:
                c = sum(1 if x < 0 else nt_min[x] for x in rhs)
                if c < nt_min[lhs]:
                    nt_min[lhs] = c
                    changed = True
        self.nt_min = nt_min


# --------------------------------------------------------------------------- matcher
class _Trie:
    def __init__(self, tokens: Sequence[bytes]):
        self.children: List[Dict[int, int]] = [{}]
        self.tok: List[List[int]] = [[]]
        for tid, t in enumerate(tokens):
            if not t:
                continue
            node = 0
            for b in t:
                nxt = self.children[node].get(b)
                if nxt is None:
                    self.children.append({})
                    self.tok.append([])
                    nxt = len(self.children) - 1
                    self.children[node][b] = nxt
                node = nxt
            self.tok[node].append(tid)


class Matcher:
    """Incremental Earley recognizer for a Grammar (state = list of item sets, one per byte)."""

    def __init__(self, grammar: Grammar):
        self.g = grammar
        self.sets: List[Set[Tuple[int, int, int]]] = [self._close([], {(k, 0, 0) for k in grammar.by_lhs[grammar.start]})]
        self.text = bytearray()

    # one Earley set: items (prod, dot, origin); `prev` = the earlier sets (for completion)
    def _close(self, prev: List[Set], items: Set[Tuple[int, int, int]]):
        """Predict/complete until fixpoint. Completions with origin == this position can only
        come from nullable symbols, which the Aycock-Horspool step below already advances over."""
        g = self.g
        cur = set(items)
        work = list(items)
        pos = len(prev)
        predicted: Set[int] = set()

        def add(it):
            if it not in cur:
                cur.add(it)
                work.append(it)

        while work:
            prod, dot, org = work.pop()
            lhs, rhs = g.prods[prod]
            if dot == len(rhs):
                if org < pos:
                    for (p2, d2, o2) in prev[org]:
                        r2 = g.prods[p2][1]
                        if d2 < len(r2) and r2[d2] == lhs:
                            add((p2, d2 + 1, o2))
                continue
            sym = rhs[dot]
            if sym < 0:
                continue
            if g.nullable[sym]:
                add((prod, dot + 1, org))
            if sym not in predicted:
                predicted.add(sym)
                for k in g.by_lhs[sym]:
                    add((k, 0, pos))
        return cur

    def _step(self, sets, b):
        g = self.g
        nxt = set()
        for prod, dot, org in sets[-1]:
            rhs = g.prods[prod][1]
            if dot < len(rhs) and rhs[dot] < 0 and b in g.classes[-rhs[dot] - 1]:
                nxt.add((prod, dot + 1, org))
        if not nxt:
            return None
        return self._close(sets, nxt)

    def feed(self, data: bytes) -> bool:
        """Consume bytes; returns False (state unchanged) if the prefix stops being viable."""
        trial = list(self.sets)
        for b in data:
            s = self._step(trial, b)
            if s is None:
                return False
            trial.append(s)
        self.sets = trial
        self.text += data
        return True

    def trial(self, data: bytes) -> "Optional[Matcher]":
        """A copy of this matcher advanced by `data`, or None if that stops being a viable prefix. Self is unchanged."""
        m = Matcher.__new__(Matcher)
        m.g = self.g
        m.sets = list(self.sets)
        m.text = bytearray(self.text)
        return m if m.feed(data) else None

    def accepting(self) -> bool:
        g = self.g
        return any(g.prods[p][0] == g.start and d == len(g.prods[p][1]) and o == 0
                   for p, d, o in self.sets[-1])

    def min_bytes_to_accept(self) -> int:
        """Fewest further bytes after which the text so far becomes a complete sentence (0 when accepting now).
        Exact: shortest completion over every parse still alive (rest of each item plus the cheapest way to
        finish its parents); used as the distance for completion guarantees. Reference implementation."""
        g, sets = self.g, self.sets
        INF = float("inf")

        def rest(prod, dot):
            return sum(1 if x < 0 else g.nt_min[x] for x in g.prods[prod][1][dot:])

        # up[(lhs, org)]: cheapest finish after a rule for `lhs` that began at set `org` has been completed
        keys, stack = {}, []

        def need(lhs, org):
            if (lhs, org) not in keys:
                keys[(lhs, org)] = None
                stack.append((lhs, org))

        for p, d, o in sets[-1]:
            need(g.prods[p][0], o)
        deps = {}
        while stack:
            lhs, org = stack.pop()
            opts = []
            if lhs == g.start and org == 0:
                opts.append((0, None))
            for p2, d2, o2 in sets[org]:
                r2 = g.prods[p2][1]
                if d2 < len(r2) and r2[d2] == lhs:
                    opts.append((rest(p2, d2 + 1), (g.prods[p2][0], o2)))
                    need(g.prods[p2][0], o2)
            deps[(lhs, org)] = opts
        up = {k: INF for k in keys}
        changed = True
        while changed:
            changed = False
            for k, opts in deps.items():
                for cost, parent in opts:
                    v = cost + (0 if parent is None else up[parent])
                    if v < up[k]:
                        up[k] = v
                        changed = True
        best = min(rest(p, d) + up[(g.prods[p][0], o)] for p, d, o in sets[-1])
        return int(best)

    def mask(self, vocab_tokens: Sequence[bytes], trie: Optional[_Trie] = None) -> np.ndarray:
        """Boolean array: tokens that keep the output a viable prefix. (EOS handled by caller.)"""
        trie = trie or _Trie(vocab_tokens)
        out = np.zeros(len(vocab_tokens), dtype=bool)
        sets = list(self.sets)

        def walk(node):
            for b, child in trie.children[node].items():
                s = self._step(sets, b)
                if s is None:
                    continue
                sets.append(s)
                for tid in trie.tok[child]:
                    out[tid] = True
                walk(child)
                sets.pop()

        walk(0)
        return out


def compile_grammar(text: str, start: str = "root") -> Grammar:
    return Grammar(text, start)


JSON_GRAMMAR = r'''
root   = ws value ws ;
value  = object | array | string | number | "true" | "false" | "null" ;
object = "{" ws (pair (ws "," ws pair)*)? ws "}" ;
pair   = string ws ":" ws value ;
array  = "[" ws (value (ws "," ws value)*)? ws "]" ;
string = /"([\x20\x21\x23-\x5b\x5d-\x7f]|[\xc2-\xdf][\x80-\xbf]|\xe0[\xa0-\xbf][\x80-\xbf]|[\xe1-\xec\xee\xef][\x80-\xbf]{2}|\xed[\x80-\x9f][\x80-\xbf]|\xf0[\x90-\xbf][\x80-\xbf]{2}|[\xf1-\xf3][\x80-\xbf]{3}|\xf4[\x80-\x8f][\x80-\xbf]{2}|\\(["\\\/bfnrt]|u[0-9a-fA-F]{4}))*"/ ;
number = /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+\-]?[0-9]+)?/ ;
ws     = /[ \t\n\r]*/ ;
'''


# --------------------------------------------------------------------------- native (C++) matcher
def to_native(grammar: Grammar):
    """Build the C++ `CfgGrammar` from a parsed Grammar."""
    from ._core import CfgGrammar
    try:
        return _to_native(CfgGrammar, grammar)
    except ValueError as e:      # e.g. a single production longer than 65535 symbols
        raise GrammarError(f"grammar too large for the native matcher: {e}") from None


def _to_native(CfgGrammar, grammar):
    return CfgGrammar([l for l, _ in grammar.prods], [list(r) for _, r in grammar.prods],
                      [sorted(c) for c in grammar.classes], [int(x) for x in grammar.nullable],
                      grammar.start)


class NativeMatcher:
    """Same interface as Matcher, backed by the C++ Earley implementation.

    `mask` takes a `cdengine.VocabTrie` (or a Vocab, using its `.trie`) and returns a bool array.
    """

    def __init__(self, grammar: Grammar, max_set_items: int = 1_000_000):
        """max_set_items bounds one Earley set; ambiguous grammars that exceed it raise ValueError
        (from C++ length_error) instead of using unbounded memory/time."""
        from ._core import CfgMatcher
        self.grammar = grammar                       # kept for the completion guard (Python reference matcher)
        self._native_grammar = to_native(grammar)   # keep alive
        self._m = CfgMatcher(self._native_grammar, max_set_items)

    def feed(self, data: bytes) -> bool:
        return self._m.feed(data)

    def accepting(self) -> bool:
        return self._m.accepting()

    def set_threads(self, n: int) -> None:
        """Threads used to build one kernel-cache entry (default min(4, hardware threads)); results do not depend on it."""
        self._m.set_threads(n)

    def reset(self) -> None:
        """Back to the empty input, keeping the mask cache (reuse one matcher across generations)."""
        self._m.reset()

    def mask(self, vocab, cached: bool = True) -> np.ndarray:
        """Viable-token mask. cached=True uses the kernel cache (same result, much faster in
        string-like states); cached=False is the plain trie walk (the reference)."""
        from .sampling import mask_to_bool
        trie = getattr(vocab, "trie", vocab)
        raw = self._m.mask_cached(trie) if cached else self._m.mask(trie)
        return mask_to_bool(raw, trie.vocab_size())

    def cache_stats(self):
        """(entries, hits, misses, total trie nodes under the stack-dependent frontiers) of the kernel cache."""
        return self._m.cache_stats()
