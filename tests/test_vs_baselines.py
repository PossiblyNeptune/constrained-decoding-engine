"""Cross-check against xgrammar and llguidance: on regex grammars, the set of allowed tokens
must be identical step by step along valid token sequences (EOS excluded). Two independent
implementations agreeing with ours is a strong oracle for the regex compiler plus token masks.

Skipped unless xgrammar, llguidance, transformers, torch and a downloadable GPT-2 tokenizer
are available. (JSON-schema masks legitimately differ between libraries; see
docs/BENCHMARKING.md, so only regex grammars are compared.)"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("xgrammar")
pytest.importorskip("llguidance")
pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import bench_baselines as bb  # noqa: E402
from cdengine.vocab import Vocab  # noqa: E402

@pytest.fixture(scope="module", params=["openai-community/gpt2", "Qwen/Qwen2.5-0.5B"])
def setup(request):
    try:
        tok = transformers.AutoTokenizer.from_pretrained(request.param)
    except Exception as e:
        pytest.skip(f"cannot load tokenizer: {e}")
    return tok, Vocab.from_tokenizer(tok)



@pytest.mark.parametrize("grammar", ["digits", "date", "email"])
@pytest.mark.parametrize("lib", ["xgrammar", "llguidance"])
def test_allowed_sets_equal_on_regex_grammars(setup, grammar, lib):
    tok, vocab = setup
    kind, spec, texts = bb.GRAMMARS[grammar]
    seqs = [tok.encode(t) for t in texts]
    V = len(vocab.tokens)
    ours = bb.Ours(vocab, V)
    theirs = bb.XGrammar(tok, V) if lib == "xgrammar" else bb.LLGuidance(tok, V)
    ours.compile(kind, spec)
    theirs.compile(kind, spec)
    _, _, fails_o, m_ours = ours.replay(seqs, want_masks=True)
    _, _, fails_t, m_theirs = theirs.replay(seqs, want_masks=True)
    assert fails_o == 0 and fails_t == 0
    eos = tok.eos_token_id
    assert len(m_ours) == len(m_theirs) > 0
    for step, (a, b) in enumerate(zip(m_ours, m_theirs)):
        a, b = a.copy(), b.copy()
        a[eos] = b[eos] = False
        empty = np.array([t == b"" for t in vocab.tokens])
        a[empty] = b[empty] = False   # special tokens: policy differs between libraries
        assert (a == b).all(), (grammar, lib, step, int((a ^ b).sum()))
