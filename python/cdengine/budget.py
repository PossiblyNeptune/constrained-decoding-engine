"""Completion guarantee under a token budget.

Plain masking keeps the output a *viable prefix*, but a model that wanders (for example
writing a long string) can run out of tokens before the grammar can finish. BudgetGuard
removes, near the end of the budget, every token after which the grammar could no longer
be completed in the tokens that remain.

Soundness: d[s] is the number of tokens needed to reach acceptance from state s using
only SINGLE-BYTE tokens (an upper bound on the true token distance; multi-byte tokens can
only be faster). A token is kept iff d[new_state] <= tokens_left_after_it. So if the
guard never empties the mask, the output is guaranteed to finish inside the budget.
It is conservative: it may forbid a token that a multi-byte route could still complete in
time. States with no single-byte route get d = -1 and are always forbidden: the guard is then
active from the first step (slower: a Python loop over the allowed tokens every step) and never
offers a token that leads into such a state. If the start state itself has d = -1, min_budget() is -1
and generate() raises.
"""
from __future__ import annotations

from collections import deque
from typing import List

import numpy as np

from ._core import Dfa, advance
from .vocab import Vocab


class BudgetGuard:
    def __init__(self, dfa: Dfa, vocab: Vocab):
        self.dfa = dfa
        self.vocab = vocab
        single = {t[0] for t in vocab.tokens if len(t) == 1}
        n = dfa.num_states()
        rev: List[List[int]] = [[] for _ in range(n)]
        for s in range(n):
            for b, t in dfa.edges(s):
                if b in single:
                    rev[t].append(s)
        d = [-1] * n
        q = deque()
        for s in range(n):
            if dfa.accepting(s):
                d[s] = 0
                q.append(s)
        while q:
            x = q.popleft()
            for p in rev[x]:
                if d[p] < 0:
                    d[p] = d[x] + 1
                    q.append(p)
        self.dist = d
        self.max_dist = max(d) if d else 0
        # A state with no single-byte route to acceptance (d = -1) can be entered through a multi-byte
        # token; once there the guard could only empty the mask. Keep the guard active from the first
        # step when any such state exists, so tokens leading into it are never offered.
        self.has_dead_states = any(x < 0 for x in d)

    def min_budget(self) -> int:
        """Smallest max_new_tokens for which completion can be guaranteed from the start."""
        return self.dist[self.dfa.start()]

    def active(self, tokens_left_after: int) -> bool:
        """False when every reachable state can still finish, so no filtering is needed."""
        return self.has_dead_states or tokens_left_after < self.max_dist

    def filter(self, state: int, allowed: np.ndarray, tokens_left_after: int) -> np.ndarray:
        """Restrict a boolean allowed-token array to tokens that can still finish in time."""
        out = np.zeros_like(allowed)
        tokens = self.vocab.tokens
        for i in np.flatnonzero(allowed):
            ns = advance(self.dfa, state, tokens[i])
            if ns >= 0 and 0 <= self.dist[ns] <= tokens_left_after:
                out[i] = True
        return out


class GrammarBudgetGuard:
    """Completion guarantee for a recursive grammar (the Earley path).

    Distance = `Matcher.min_bytes_to_accept()`, the exact fewest bytes still needed. Every byte the grammar can
    use has a single-byte token (checked at construction), so the token distance is at most the byte distance:
    a token is safe iff the state after it needs no more bytes than the tokens left after it. At the start,
    min_budget() <= max_new_tokens makes some token always safe (the first byte of a shortest completion), so
    the guard never empties the mask. Evaluating a token costs a Python Earley feed, so generate() checks only
    the chosen token and re-draws if it is unsafe (rejection sampling gives the distribution renormalised over
    the safe tokens) instead of filtering the whole mask; `filter` is the exhaustive fallback.
    """

    def __init__(self, grammar, vocab: Vocab):
        from .cfg import Matcher
        self._Matcher = Matcher
        self.grammar = grammar
        self.vocab = vocab
        single = {t[0] for t in vocab.tokens if len(t) == 1}
        used = set().union(*grammar.classes) if grammar.classes else set()
        missing = sorted(used - single)
        if missing:
            raise ValueError(f"vocabulary lacks single-byte tokens for grammar bytes {missing[:8]}; "
                             f"no completion guarantee is possible")
        self.shadow = Matcher(grammar)

    def min_budget(self) -> int:
        return self._Matcher(self.grammar).min_bytes_to_accept()

    def reset(self):
        self.shadow = self._Matcher(self.grammar)

    def feed(self, token_bytes: bytes):
        if not self.shadow.feed(token_bytes):
            raise RuntimeError("completion guard: shadow matcher rejected an allowed token (internal error)")

    def safe(self, token_id: int, tokens_left_after: int) -> bool:
        t = self.shadow.trial(self.vocab.tokens[token_id])
        return t is not None and t.min_bytes_to_accept() <= tokens_left_after

    def filter(self, allowed: np.ndarray, tokens_left_after: int) -> np.ndarray:
        out = np.zeros_like(allowed)
        for i in np.flatnonzero(allowed):
            if self.safe(int(i), tokens_left_after):
                out[i] = True
        return out
