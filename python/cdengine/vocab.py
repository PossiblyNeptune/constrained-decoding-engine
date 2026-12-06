"""Tokenizer vocabulary as raw bytes, plus a bundle of trie + per-grammar caches."""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from ._core import VocabTrie


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2's reversible byte <-> printable-unicode map."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_UNICODE_TO_BYTE = {v: k for k, v in _bytes_to_unicode().items()}
_BYTE_FALLBACK = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _types(node, out: set) -> set:
    if isinstance(node, dict):
        if "type" in node:
            out.add(node["type"])
        for v in node.values():
            _types(v, out)
    elif isinstance(node, list):
        for v in node:
            _types(v, out)
    return out


def _backend(tokenizer):
    return getattr(tokenizer, "backend_tokenizer", tokenizer)


def token_bytes(tokenizer, vocab_size: Optional[int] = None) -> List[bytes]:
    """Raw bytes of every token id. Special tokens map to b"" (never allowed by a mask;
    EOS is handled separately). `vocab_size` pads with b"" to the model's logit width.

    Supports byte-level BPE (GPT-2/Llama-3/Qwen style) and SentencePiece-style
    vocabularies (Metaspace / byte fallback). Anything else falls back to UTF-8 of the
    token string, which is only right for plain-text vocabularies.
    """
    tok = _backend(tokenizer)
    spec = json.loads(tok.to_str())
    kinds = _types(spec.get("decoder"), set()) | _types(spec.get("pre_tokenizer"), set())
    byte_level = "ByteLevel" in kinds
    sentencepiece = (not byte_level) and bool({"Metaspace", "ByteFallback"} & kinds)

    vocab = tok.get_vocab(with_added_tokens=True)
    special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    size = max(max(vocab.values()) + 1, vocab_size or 0)
    out: List[bytes] = [b""] * size
    for text, i in vocab.items():
        if i in special:
            continue
        if byte_level:
            try:
                out[i] = bytes(_UNICODE_TO_BYTE[c] for c in text)
            except KeyError:  # added non-special token containing ordinary text
                out[i] = text.encode("utf-8")
        elif sentencepiece:
            m = _BYTE_FALLBACK.match(text)
            out[i] = bytes([int(m.group(1), 16)]) if m else text.replace("▁", " ").encode("utf-8")
        else:
            out[i] = text.encode("utf-8")
    return out


class Vocab:
    """Token bytes + trie, built once and shared by every grammar."""

    def __init__(self, tokens: List[bytes]):
        self.tokens = tokens
        self.size = len(tokens)
        self.trie = VocabTrie(tokens)

    @classmethod
    def from_tokenizer(cls, tokenizer, vocab_size: Optional[int] = None) -> "Vocab":
        return cls(token_bytes(tokenizer, vocab_size))
