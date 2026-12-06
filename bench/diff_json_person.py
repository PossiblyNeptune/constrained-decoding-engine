"""Explain where xgrammar / llguidance / outlines-core masks differ from cdengine on json_person (GPT-2).
For each library and each differing step: the text consumed so far and a sample of tokens only we allow / only they allow
(EOS and empty-byte tokens excluded, like bench_baselines). Output: stdout, saved to results/diff_json_person_<date>.txt"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_baselines as B
from transformers import AutoTokenizer
from cdengine.vocab import Vocab

hf = AutoTokenizer.from_pretrained("openai-community/gpt2")
vocab = Vocab.from_tokenizer(hf); V = len(vocab.tokens); EOS = hf.eos_token_id
special = np.array([t == b"" for t in vocab.tokens])
kind, spec, texts = B.GRAMMARS["json_person"]
seqs = [hf.encode(t) for t in texts]
engs = [B.Ours(vocab, V), B.XGrammar(hf, V), B.LLGuidance(hf, V), B.OutlinesCore(hf, V, "openai-community/gpt2")]
res = {}
for e in engs:
    e.compile(kind, spec)
    res[e.name] = e.replay(seqs, want_masks=True)[3]
prefixes = [hf.decode(s[:k]) for s in seqs for k in range(len(s))]
ref = res["cdengine"]
for name in ("xgrammar", "llguidance", "outlines-core"):
    print(f"== {name}: steps={len(ref)}")
    cats = Counter(); shown = 0
    for i, (a, b) in enumerate(zip(ref, res[name])):
        a, b = a.copy(), b.copy(); a[EOS] = b[EOS] = False; a[special] = b[special] = False
        if (a == b).all(): continue
        ours_only = [hf.decode([t]) for t in np.where(a & ~b)[0]]
        theirs_only = [hf.decode([t]) for t in np.where(b & ~a)[0]]
        ws = lambda L: sum(1 for x in L if x.strip() == "")
        cats[("ours_only_n>0" if ours_only else "") + ("/theirs_only_n>0" if theirs_only else "")] += 1
        if theirs_only and name == 'llguidance':
            print(f"  THEIRS-ONLY step {i} after {prefixes[i][-30:]!r}: {len(theirs_only)} {theirs_only[:8]}")
        if shown < 6:
            shown += 1
            print(f"  step {i} after {prefixes[i][-30:]!r}: only-ours={len(ours_only)} {ours_only[:6]} only-theirs={len(theirs_only)} {theirs_only[:6]}")
    print("  categories:", dict(cats))
