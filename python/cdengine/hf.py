"""Constrained generation with a Hugging Face causal LM (own sampling loop).

Requires torch + transformers (pip install torch transformers). Runs on CPU or GPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ._core import Dfa, MaskCache, advance
from .sampling import mask_to_bool
from .vocab import Vocab


class AdditiveMasks:
    """Per-state float32 arrays holding 0 for allowed tokens and -inf for the rest.

    Adding one of these to the logits is about 17x cheaper than np.where(allowed, logits, -inf)
    (bench/bench_apply.py, results/apply_mask_*.csv: 13.5 us vs 233 us at width 50257, 35 us vs 755 us at 151665). Each array costs 4 bytes per
    vocabulary entry, so the store is bounded: the oldest entries are evicted first.
    """

    def __init__(self, cache: MaskCache, vocab_size: int, max_entries: int = 256):
        self._cache = cache
        self._v = vocab_size
        self._max = max_entries
        self._items: dict = {}

    def get(self, state: int):
        """Returns (additive mask, number of allowed tokens) for an automaton state."""
        hit = self._items.get(state)
        if hit is not None:
            return hit
        allowed = mask_to_bool(self._cache.get(state), self._v)
        add = np.where(allowed, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
        item = (add, int(allowed.sum()))
        if len(self._items) >= self._max:
            self._items.pop(next(iter(self._items)))
        self._items[state] = item
        return item


class DeadEnd(RuntimeError):
    """No token can continue the output (the vocabulary cannot express the grammar)."""


@dataclass
class Generation:
    text: str
    raw: bytes
    token_ids: List[int]
    complete: bool                    # automaton in an accepting state at the end
    model_seconds: float
    mask_seconds: float
    total_seconds: float
    steps: int
    step_mask_seconds: List[float] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        return self.steps / self.total_seconds if self.total_seconds else 0.0


def generate(model, tokenizer, prompt: str, dfa: Optional[Dfa] = None, *,
             vocab: Optional[Vocab] = None, cache: Optional[MaskCache] = None,
             masks: Optional["AdditiveMasks"] = None, max_new_tokens: int = 64, temperature: float = 0.0, seed: int = 0,
             eos_token_id: Optional[int] = None,
             guarantee_completion: bool = False,
             grammar=None) -> Generation:
    """Generate up to max_new_tokens, constrained to `dfa` if given.

    Reuse `vocab`, `cache` and `masks` across calls with the same grammar: they hold the
    per-state masks, so only the first visit to each automaton state pays to build one.

    The mask applied at each step allows exactly the tokens that keep the output a
    viable prefix of the language; EOS is allowed only when the output already
    matches. With dfa=None this is plain unconstrained decoding (the baseline).

    grammar=<cdengine.cfg.Grammar> constrains by a recursive grammar instead of a DFA (C++ Earley
    matcher with a per-kernel mask cache; pass a NativeMatcher instead of a Grammar to reuse the
    cache across calls). With guarantee_completion=True a GrammarBudgetGuard (budget.py) rejects, and re-draws,
    chosen tokens after which the grammar could no longer finish in the remaining budget.

    guarantee_completion=True adds a BudgetGuard: near the end of max_new_tokens it drops
    tokens that could no longer finish the grammar in time (see budget.py), so the result
    is complete whenever max_new_tokens >= the guard's min_budget(). Costs a Python loop
    over the allowed tokens, only on the last few steps. Raises ValueError if the budget
    is too small.
    """
    import torch

    rng = np.random.default_rng(seed)
    if eos_token_id is None:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

    if grammar is not None:
        if dfa is not None:
            raise ValueError("grammar cannot be combined with dfa")
        from .cfg import NativeMatcher
        if vocab is None:
            vocab = Vocab.from_tokenizer(tokenizer, model.config.vocab_size)
        if isinstance(grammar, NativeMatcher):   # reuse one matcher across calls to keep its mask cache
            cfg_m = grammar
            cfg_m.reset()
        else:
            cfg_m = NativeMatcher(grammar)
        cfg_guard = None
        if guarantee_completion:
            from .budget import GrammarBudgetGuard
            g_obj = grammar.grammar if isinstance(grammar, NativeMatcher) else grammar
            cfg_guard = GrammarBudgetGuard(g_obj, vocab)
            if cfg_guard.min_budget() > max_new_tokens:
                raise ValueError(f"max_new_tokens={max_new_tokens} cannot guarantee completion "
                                 f"(needs at least {cfg_guard.min_budget()})")
    else:
        cfg_m = None
        cfg_guard = None

    state = dfa.start() if dfa is not None else None
    if dfa is not None:
        if vocab is None:
            vocab = Vocab.from_tokenizer(tokenizer, model.config.vocab_size)
        if cache is None:
            cache = MaskCache(dfa, vocab.trie)
        if masks is None:
            masks = AdditiveMasks(cache, model.config.vocab_size)

    guard = None
    if dfa is not None and guarantee_completion:
        from .budget import BudgetGuard
        guard = BudgetGuard(dfa, vocab)
        if not 0 <= guard.min_budget() <= max_new_tokens:
            raise ValueError(f"max_new_tokens={max_new_tokens} cannot guarantee completion "
                             f"(needs at least {guard.min_budget()}; -1 = unreachable)")

    out_ids: List[int] = []
    raw = bytearray()
    past = None
    cur = ids
    model_s = mask_s = 0.0
    step_mask: List[float] = []
    t_start = time.perf_counter()

    with torch.no_grad():
        for step_i in range(max_new_tokens):
            t0 = time.perf_counter()
            out = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1].float().cpu().numpy()
            model_s += time.perf_counter() - t0

            if cfg_m is not None:
                t1 = time.perf_counter()
                allowed = cfg_m.mask(vocab)[:logits.shape[0]]
                if allowed.shape[0] < logits.shape[0]:   # vocabulary narrower than the logits: pad as "not allowed"
                    allowed = np.concatenate([allowed, np.zeros(logits.shape[0] - allowed.shape[0], dtype=bool)])
                accepting = cfg_m.accepting()
                eos_ok = eos_token_id is not None and eos_token_id < logits.shape[0] and accepting
                n_allowed = int(allowed.sum())
                if n_allowed == 0 and not eos_ok:
                    if accepting:
                        break
                    raise DeadEnd(f"no legal token after {bytes(raw)!r}")
                masked = np.where(allowed, logits, np.float32(-np.inf))
                if eos_ok:
                    masked[eos_token_id] = logits[eos_token_id]
                logits = masked
                dt = time.perf_counter() - t1
                mask_s += dt
                step_mask.append(dt)
            elif dfa is not None:
                t1 = time.perf_counter()
                add, n_allowed = masks.get(state)
                left_after = max_new_tokens - step_i - 1
                if guard is not None and guard.active(left_after):
                    allowed = mask_to_bool(cache.get(state), model.config.vocab_size)
                    allowed = guard.filter(state, allowed, left_after)
                    add = np.where(allowed, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
                    n_allowed = int(allowed.sum())
                accepting = dfa.accepting(state)
                eos_ok = eos_token_id is not None and eos_token_id < logits.shape[0] and accepting
                if n_allowed == 0 and not eos_ok:
                    if accepting:
                        break  # finished and nothing more can be added
                    raise DeadEnd(f"no legal token after {bytes(raw)!r}")
                masked = logits + add
                if eos_ok:  # EOS is never in a mask (special tokens are empty); allow it here
                    masked[eos_token_id] = logits[eos_token_id]
                logits = masked
                dt = time.perf_counter() - t1
                mask_s += dt
                step_mask.append(dt)

            left_after = max_new_tokens - step_i - 1
            tries = 0
            while True:
                if temperature <= 0:
                    tok = int(np.argmax(logits))
                else:
                    z = logits / temperature
                    z = z - z.max()
                    p = np.exp(z)
                    p /= p.sum()
                    tok = int(rng.choice(len(p), p=p))
                if cfg_guard is None or tok == eos_token_id or cfg_guard.safe(tok, left_after):
                    break
                tries += 1
                logits = logits.copy()
                logits[tok] = -np.inf
                if tries > 64 or not np.isfinite(logits).any():   # many rejections: filter exhaustively instead
                    safe_ok = cfg_guard.filter(np.isfinite(logits), left_after)
                    if eos_token_id is not None and eos_token_id < logits.shape[0] and np.isfinite(logits[eos_token_id]):
                        safe_ok[eos_token_id] = True
                    if not safe_ok.any():
                        raise DeadEnd(f"completion guard found no safe token after {bytes(raw)!r}")
                    logits = np.where(safe_ok, logits, np.float32(-np.inf))
                    tries = -10**9

            if eos_token_id is not None and tok == eos_token_id:
                break
            out_ids.append(tok)
            if cfg_m is not None:
                piece = vocab.tokens[tok]
                raw += piece
                if not cfg_m.feed(piece):
                    raise RuntimeError("mask allowed a token that kills the grammar (internal error)")
                if cfg_guard is not None:
                    cfg_guard.feed(piece)
            elif dfa is not None:
                piece = vocab.tokens[tok]
                raw += piece
                state = advance(dfa, state, piece)
                if state < 0:
                    raise RuntimeError("mask allowed a token that kills the automaton (internal error)")
            cur = torch.tensor([[tok]], device=model.device)

    total = time.perf_counter() - t_start
    if cfg_m is not None:
        text = bytes(raw).decode("utf-8", errors="replace")
        complete = cfg_m.accepting()
    elif dfa is not None:
        text = bytes(raw).decode("utf-8", errors="replace")
        complete = dfa.accepting(state)
    else:
        text = tokenizer.decode(out_ids)
        raw = bytearray(text.encode("utf-8"))
        complete = False
    return Generation(text=text, raw=bytes(raw), token_ids=out_ids, complete=complete,
                      model_seconds=model_s, mask_seconds=mask_s, total_seconds=total,
                      steps=len(out_ids), step_mask_seconds=step_mask)
