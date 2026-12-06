"""Helpers for property tests: sample strings the automaton accepts."""
from __future__ import annotations

import random
from collections import deque
from typing import List

from ._core import Dfa


def distance_to_accept(dfa: Dfa) -> List[int]:
    """Shortest number of bytes from each state to an accepting state (BFS on reverse edges)."""
    n = dfa.num_states()
    rev = [[] for _ in range(n)]
    for s in range(n):
        for _, t in dfa.edges(s):
            rev[t].append(s)
    dist = [-1] * n
    q = deque()
    for s in range(n):
        if dfa.accepting(s):
            dist[s] = 0
            q.append(s)
    while q:
        x = q.popleft()
        for p in rev[x]:
            if dist[p] < 0:
                dist[p] = dist[x] + 1
                q.append(p)
    return dist


def random_accepted(dfa: Dfa, rng: random.Random, max_len: int = 200,
                    stop_prob: float = 0.3, dist: List[int] = None) -> bytes:
    """Random walk that always ends in an accepting state.

    Walks randomly for up to max_len bytes, then follows shortest paths to acceptance.
    """
    if dist is None:
        dist = distance_to_accept(dfa)
    state = dfa.start()
    if dist[state] < 0:
        raise ValueError("automaton accepts nothing")
    out = bytearray()
    while True:
        if dfa.accepting(state) and (len(out) >= max_len or rng.random() < stop_prob):
            return bytes(out)
        edges = dfa.edges(state)
        if not edges:  # trimmed automaton: no edges means this state accepts
            return bytes(out)
        if len(out) >= max_len:  # head for the nearest accepting state
            edges = [e for e in edges if dist[e[1]] == dist[state] - 1]
        b, state = rng.choice(edges)
        out.append(b)
