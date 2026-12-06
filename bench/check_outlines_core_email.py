"""Replay token sequences of valid emails through outlines-core's Guide and report the first token it refuses.
Each text is also checked against the regex with Python's `regex` module. Usage: python bench/check_outlines_core_email.py"""
import regex
from transformers import AutoTokenizer
from outlines_core import Guide, Index, Vocabulary
PAT = r"[a-z0-9._]+@[a-z0-9.]+\.[a-z]{2,}"
tok = AutoTokenizer.from_pretrained("gpt2")
idx = Index(PAT, Vocabulary.from_pretrained("gpt2"))
for t in ["alice.smith@example.com", "bob99@mail.co.uk", "x@y.io", "dev.team_1@corp.example.org"]:
    g, ids, bad = Guide(idx), tok.encode(t), None
    for k, i in enumerate(ids):
        if not g.accepts_tokens([i]):
            bad = (k, tok.decode(i)); break
        g.advance(i, False)
    print(f"{t!r}: regex_fullmatch={bool(regex.fullmatch(PAT, t))} tokens={[tok.decode(j) for j in ids]} "
          f"first_refused={bad}")

# Minimal reproduction (also uses Index directly, no Guide): the second '.' of "a@b.c.dd" is not in the allowed set.
PAT2 = r"a+@[a-z.]+\.[a-z]+"
idx2, g2, ids2 = Index(PAT2, Vocabulary.from_pretrained("gpt2")), None, tok.encode("a@b.c.dd")
g2 = Guide(idx2)
print(f"\nminimal: pattern={PAT2!r} regex_fullmatch={bool(regex.fullmatch(PAT2, 'a@b.c.dd'))} tokens={[tok.decode(j) for j in ids2]}")
for k, i in enumerate(ids2):
    ok = i in idx2.get_allowed_tokens(g2.get_state())
    print(f"  step {k} {tok.decode(i)!r} allowed={ok}")
    if not ok:
        break
    g2.advance(i, False)
