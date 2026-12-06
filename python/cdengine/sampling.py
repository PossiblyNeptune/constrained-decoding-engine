"""Helpers that connect C++ bitset masks to logits (numpy)."""
from __future__ import annotations

import numpy as np


def mask_to_bool(mask_bytes: bytes, vocab_size: int) -> np.ndarray:
    """Unpack a packed little-endian uint64 bitset into a bool array."""
    words = np.frombuffer(mask_bytes, dtype="<u8")
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:vocab_size].astype(bool)


def apply_mask(logits: np.ndarray, mask_bytes: bytes) -> np.ndarray:
    """Set logits of disallowed tokens to -inf (returns a new array)."""
    allowed = mask_to_bool(mask_bytes, logits.shape[-1])
    out = np.where(allowed, logits, -np.inf)
    return out
