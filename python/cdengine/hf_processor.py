"""Plug the engine into `transformers`' own `model.generate(...)` as a LogitsProcessor.

    from cdengine.hf_processor import ConstrainedLogitsProcessor
    proc = ConstrainedLogitsProcessor(tokenizer, dfa=cd.compile_schema(schema), vocab_size=model.config.vocab_size)
    out = model.generate(**inputs, logits_processor=LogitsProcessorList([proc]), max_new_tokens=64, do_sample=False)

Supported: greedy and sampling (num_beams=1), any batch size (each row has its own automaton state), either a DFA
(regex / schema) or a grammar (`cdengine.cfg.Grammar` or `NativeMatcher`; one NativeMatcher per row is created from
a Grammar). A processor is single-use: build a new one per `generate` call (or call `reset()`).
Beam search reorders rows, which this per-row state cannot follow; it is detected and raises.
EOS is allowed only when the output so far is complete; the empty-byte special tokens are never allowed.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from transformers import LogitsProcessor

from ._core import MaskCache, advance
from .hf import AdditiveMasks, DeadEnd
from .vocab import Vocab


class ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, *, dfa=None, grammar=None, vocab: Optional[Vocab] = None,
                 vocab_size: Optional[int] = None, eos_token_id: Optional[int] = None,
                 cache: Optional[MaskCache] = None, masks: Optional[AdditiveMasks] = None):
        if (dfa is None) == (grammar is None):
            raise ValueError("pass exactly one of dfa= or grammar=")
        self.vocab = vocab or Vocab.from_tokenizer(tokenizer, vocab_size)
        self.eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        self.dfa, self.grammar = dfa, grammar
        if dfa is not None:
            self.cache = cache or MaskCache(dfa, self.vocab.trie)
            self.masks = masks
        self.reset()

    def reset(self):
        self._states = None      # per row: DFA state int, or NativeMatcher
        self._prev = None        # input_ids seen on the previous call (to detect row reordering)
        self._done = None

    def _init_rows(self, n):
        if self.dfa is not None:
            self._states = [self.dfa.start()] * n
        else:
            from .cfg import NativeMatcher
            if isinstance(self.grammar, NativeMatcher) and n == 1:
                self.grammar.reset()
                self._states = [self.grammar]
            else:
                g = self.grammar.grammar if isinstance(self.grammar, NativeMatcher) else self.grammar
                self._states = [NativeMatcher(g) for _ in range(n)]
        self._done = [False] * n

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        n, width = scores.shape
        if self._states is None:
            self._init_rows(n)
            if self.dfa is not None and self.masks is None:
                self.masks = AdditiveMasks(self.cache, width)
        else:
            if self._prev is None or input_ids.shape[1] != self._prev.shape[1] + 1 \
                    or not torch.equal(input_ids[:, :-1], self._prev):
                raise RuntimeError("input_ids changed in a way the processor cannot follow "
                                   "(beam search or a reused processor); use num_beams=1 and a fresh processor")
            for r in range(n):
                tok = int(input_ids[r, -1])
                if self._done[r]:
                    continue
                if self.eos is not None and tok == self.eos:
                    self._done[r] = True
                    continue
                piece = self.vocab.tokens[tok] if tok < len(self.vocab.tokens) else b""
                if self.dfa is not None:
                    s = advance(self.dfa, self._states[r], piece)
                    if s < 0:
                        raise RuntimeError(f"row {r}: token {tok} is not allowed by the automaton "
                                           "(was the processor applied to every step?)")
                    self._states[r] = s
                elif not self._states[r].feed(piece):
                    raise RuntimeError(f"row {r}: token {tok} is not allowed by the grammar")
        self._prev = input_ids.clone()

        add = np.zeros((n, width), dtype=np.float32)
        for r in range(n):
            if self._done[r]:
                continue   # finished rows are padded by generate(); leave their scores alone
            if self.dfa is not None:
                a, cnt = self.masks.get(self._states[r])
                row = a.copy()
                accepting = self.dfa.accepting(self._states[r])
            else:
                allowed = self._states[r].mask(self.vocab)[:width]
                if allowed.shape[0] < width:
                    allowed = np.concatenate([allowed, np.zeros(width - allowed.shape[0], dtype=bool)])
                row = np.where(allowed, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
                cnt = int(allowed.sum())
                accepting = self._states[r].accepting()
            eos_ok = self.eos is not None and self.eos < width and accepting
            if eos_ok:
                row[self.eos] = 0.0
            if cnt == 0 and not eos_ok:
                raise DeadEnd(f"row {r}: no legal token (vocabulary cannot express the grammar here)")
            add[r] = row
        return scores + torch.from_numpy(add).to(device=scores.device, dtype=scores.dtype)
