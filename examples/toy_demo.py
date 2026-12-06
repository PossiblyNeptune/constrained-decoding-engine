"""Constrained decoding with a fake 'model' (random logits) so it runs with no
ML dependencies. Output is always a valid integer even though the 'model' is
pure noise.  Run: python examples/toy_demo.py
"""
import numpy as np

import cdengine as cd

rng = np.random.default_rng(0)
vocab = [b"0", b"1", b"7", b"42", b"123", b"a", b"b", b"hello", b" ", b"<eos>"]
EOS = len(vocab) - 1

dfa = cd.Dfa()
s0, s1 = dfa.add_state(False), dfa.add_state(True)
dfa.add_range(s0, ord("0"), ord("9"), s1)
dfa.add_range(s1, ord("0"), ord("9"), s1)
dfa.set_start(s0)
trie = cd.VocabTrie(vocab)

state, out = dfa.start(), b""
for _ in range(8):
    logits = rng.normal(size=len(vocab))
    mask = cd.trie_mask(dfa, state, trie)
    allowed = cd.mask_to_bool(mask, len(vocab))
    # EOS allowed only when the DFA is in an accepting state.
    allowed[EOS] = dfa.accepting(state)
    masked = np.where(allowed, logits, -np.inf)
    tok = int(np.argmax(masked))
    if tok == EOS:
        break
    out += vocab[tok]
    state = cd.advance(dfa, state, vocab[tok])
print("generated:", out.decode(), "| valid integer:", out.isdigit())
