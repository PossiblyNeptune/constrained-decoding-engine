"""Tests that need a real tokenizer / tiny model from the Hugging Face hub.
Skipped automatically when the packages or network access are missing."""
import re
import numpy as np

import pytest

pytest.importorskip("tokenizers")
import cdengine as cd  # noqa: E402
from cdengine.vocab import Vocab, token_bytes  # noqa: E402


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    from tokenizers import Tokenizer
    try:
        return Tokenizer.from_pretrained("openai-community/gpt2")
    except Exception as e:  # network / hub problems
        pytest.skip(f"cannot download tokenizer: {e}")


def test_token_bytes_round_trip(gpt2_tokenizer):
    toks = token_bytes(gpt2_tokenizer)
    assert len(toks) >= 50257
    for text in ["Hello, world!", "naïve café 日本語 😀", "  spaces\tand\nnewlines  ",
                 '{"a": [1, 2.5e3, null]}']:
        ids = gpt2_tokenizer.encode(text).ids
        assert b"".join(toks[i] for i in ids) == text.encode("utf-8")
    assert toks[50256] == b""  # <|endoftext|> is special


def test_real_vocab_masks_match_oracle(gpt2_tokenizer):
    """Full-vocabulary check: token allowed <=> prefix+token is a viable prefix."""
    regex = pytest.importorskip("regex")
    vocab = Vocab.from_tokenizer(gpt2_tokenizer)
    pattern = rb"[0-9]{3}-[0-9]{4}"
    rx = regex.compile(pattern)
    dfa = cd.compile_regex(pattern.decode())
    for prefix in [b"", b"5", b"555", b"555-", b"555-12", b"555-1234"]:
        state = cd.advance(dfa, dfa.start(), prefix)
        assert state >= 0
        assert cd.naive_mask(dfa, state, vocab.trie) == cd.trie_mask(dfa, state, vocab.trie)
        allowed = cd.mask_to_bool(cd.trie_mask(dfa, state, vocab.trie), vocab.size)
        for i, tok in enumerate(vocab.tokens):
            expected = tok != b"" and rx.fullmatch(prefix + tok, partial=True) is not None
            assert bool(allowed[i]) == expected, (prefix, i, tok)
    assert not allowed[50256]  # EOS/special tokens are never in the mask


@pytest.fixture(scope="module")
def tiny_model():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    try:
        tok = tf.AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
        model = tf.AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2")
    except Exception as e:
        pytest.skip(f"cannot download tiny model: {e}")
    model.eval()
    return tok, model


@pytest.fixture(scope="module")
def tiny_vocab(tiny_model):
    tok, model = tiny_model
    return Vocab.from_tokenizer(tok, model.config.vocab_size)


@pytest.mark.parametrize("pattern", [r"[0-9]{3}-[0-9]{4}", r"(yes|no|maybe)",
                                     r"-?[0-9]{1,3}\.[0-9]{2}"])
@pytest.mark.parametrize("temperature", [0.0, 1.5])
def test_bounded_patterns_always_complete(tiny_model, tiny_vocab, pattern, temperature):
    from cdengine.hf import generate
    tok, model = tiny_model
    dfa = cd.compile_regex(pattern)
    for seed in range(4):
        g = generate(model, tok, "Answer:", dfa, vocab=tiny_vocab, max_new_tokens=40,
                     temperature=temperature, seed=seed)
        assert g.complete, (pattern, g.text)
        assert re.fullmatch(pattern, g.text), (pattern, g.text)


def test_unbounded_pattern_is_always_a_viable_prefix(tiny_model, tiny_vocab):
    """Without a completion guarantee, hitting max_new_tokens leaves a valid prefix
    (not necessarily a full match). The guarantee we do make: never invalid."""
    from cdengine.hf import generate
    tok, model = tiny_model
    dfa = cd.compile_regex(r"-?[0-9]+\.[0-9]{2}")
    for seed in range(4):
        g = generate(model, tok, "Answer:", dfa, vocab=tiny_vocab, max_new_tokens=12,
                     temperature=1.0, seed=seed)
        assert cd.advance(dfa, dfa.start(), g.raw) >= 0
        if g.complete:
            assert re.fullmatch(r"-?[0-9]+\.[0-9]{2}", g.text)


def test_generation_json_schema(tiny_model, tiny_vocab):
    import json
    import jsonschema
    from cdengine.hf import generate
    tok, model = tiny_model
    schema = {"type": "object",
              "properties": {"city": {"type": "string", "maxLength": 8},
                             "pop": {"enum": [1000, 20000, 350000]},  # unbounded ints can eat the token budget
                             "coastal": {"type": "boolean"}},
              "required": ["city", "pop", "coastal"]}
    dfa = cd.compile_schema(schema)
    for seed in range(5):
        g = generate(model, tok, "Describe a city as JSON:", dfa, vocab=tiny_vocab,
                     max_new_tokens=120,
                     temperature=1.0, seed=seed)
        assert g.complete, g.text
        jsonschema.validate(json.loads(g.text), schema)


@pytest.mark.parametrize("budget", [4, 5, 8, 12])
@pytest.mark.parametrize("temperature", [0.0, 1.5])
def test_completion_guarantee_on_unbounded_pattern(tiny_model, tiny_vocab, budget, temperature):
    """With guarantee_completion, an unbounded pattern still finishes inside the budget."""
    from cdengine.budget import BudgetGuard
    from cdengine.hf import generate
    tok, model = tiny_model
    pat = r"-?[0-9]+\.[0-9]{2}"
    dfa = cd.compile_regex(pat)
    assert BudgetGuard(dfa, tiny_vocab).min_budget() <= budget  # needs 4: digit . digit digit
    for seed in range(6):
        g = generate(model, tok, "Answer:", dfa, vocab=tiny_vocab, max_new_tokens=budget,
                     temperature=temperature, seed=seed, guarantee_completion=True)
        assert g.complete and re.fullmatch(pat, g.text), (budget, seed, g.text)
        assert g.steps <= budget


def test_budget_too_small_raises(tiny_model, tiny_vocab):
    from cdengine.hf import generate
    tok, model = tiny_model
    dfa = cd.compile_regex(r"[0-9]{6}")
    with pytest.raises(ValueError):
        generate(model, tok, "Answer:", dfa, vocab=tiny_vocab, max_new_tokens=3,
                 guarantee_completion=True)


def test_budget_guard_distance_is_sound(tiny_vocab):
    """d[s] must be achievable: following single-byte tokens reaches acceptance in d[s] steps."""
    from cdengine.budget import BudgetGuard
    dfa = cd.compile_regex(r"(ab|[0-9]{2,4})x?")
    g = BudgetGuard(dfa, tiny_vocab)
    singles = {t[0] for t in tiny_vocab.tokens if len(t) == 1}
    for s in range(dfa.num_states()):
        if g.dist[s] < 0:
            continue
        cur, steps = s, 0
        while not dfa.accepting(cur):
            nxt = [t for b, t in dfa.edges(cur) if b in singles and g.dist[t] == g.dist[cur] - 1]
            assert nxt
            cur, steps = nxt[0], steps + 1
        assert steps == g.dist[s]


def test_generate_with_recursive_grammar(tiny_model, tiny_vocab):
    """Balanced brackets of unbounded depth: the output is always a viable prefix, and any
    run that stops in an accepting state is balanced."""
    from cdengine.cfg import Grammar
    from cdengine.hf import generate
    tok, model = tiny_model
    g = Grammar('root = "[" root "]" root | "" ;')
    done = 0
    for seed in range(8):
        out = generate(model, tok, "Answer:", grammar=g, vocab=tiny_vocab, max_new_tokens=30,
                       temperature=1.5, seed=seed)
        d = 0
        for ch in out.text:
            assert ch in "[]"
            d += 1 if ch == "[" else -1
            assert d >= 0
        if out.complete:
            assert d == 0
            done += 1
    assert done >= 1   # EOS in an accepting state (empty or balanced) ended at least one run


def test_generate_grammar_rejects_dfa(tiny_model, tiny_vocab):
    from cdengine.cfg import Grammar
    from cdengine.hf import generate
    tok, model = tiny_model
    with pytest.raises(ValueError):
        generate(model, tok, "x", cd.compile_regex("a"), grammar=Grammar('root = "a" ;'),
                 vocab=tiny_vocab, max_new_tokens=2)


def test_generate_json_grammar_is_always_a_valid_prefix(tiny_model, tiny_vocab):
    import json
    from cdengine.cfg import Grammar, JSON_GRAMMAR, Matcher
    from cdengine.hf import generate
    tok, model = tiny_model
    g = Grammar(JSON_GRAMMAR)
    for seed in range(4):
        out = generate(model, tok, "JSON:", grammar=g, vocab=tiny_vocab, max_new_tokens=40,
                       temperature=1.2, seed=seed)
        assert Matcher(g).feed(out.raw)          # viable prefix per the reference matcher
        if out.complete:
            json.loads(out.text)


def test_generate_reuses_native_matcher_cache(tiny_model, tiny_vocab):
    from cdengine.cfg import Grammar, JSON_GRAMMAR, NativeMatcher
    from cdengine.hf import generate
    tok, model = tiny_model
    m = NativeMatcher(Grammar(JSON_GRAMMAR))
    kw = dict(vocab=tiny_vocab, max_new_tokens=12, temperature=1.0)
    generate(model, tok, "J:", grammar=m, seed=0, **kw)
    first = m.cache_stats()
    generate(model, tok, "J:", grammar=m, seed=0, **kw)
    second = m.cache_stats()
    assert second[0] == first[0] and second[1] > first[1]      # no new entries, more hits


@pytest.mark.parametrize("name", ["Qwen/Qwen2.5-0.5B"])
def test_other_tokenizer_round_trip_and_masks(name):
    """A second byte-level BPE vocabulary (150k tokens): bytes round-trip, and full-vocabulary
    masks equal the `regex` oracle's viable-prefix answer."""
    regex = pytest.importorskip("regex")
    from tokenizers import Tokenizer
    try:
        tk = Tokenizer.from_pretrained(name)
    except Exception as e:
        pytest.skip(f"cannot download tokenizer: {e}")
    toks = token_bytes(tk)
    for text in ["Hello, world!", "naïve café 日本語 😀", "  spaces\tand\nnewlines  ", '{"a": [1, 2.5e3, null]}']:
        assert b"".join(toks[i] for i in tk.encode(text).ids) == text.encode("utf-8")
    vocab = Vocab(toks)
    pattern = r"-?[0-9]{1,3}(\.[0-9]{2})?"
    rx = regex.compile(pattern.encode())
    dfa = cd.compile_regex(pattern)
    for prefix in [b"", b"-", b"12", b"123", b"12."]:
        state = cd.advance(dfa, dfa.start(), prefix)
        allowed = cd.mask_to_bool(cd.trie_mask(dfa, state, vocab.trie), vocab.size)
        assert cd.naive_mask(dfa, state, vocab.trie) == cd.trie_mask(dfa, state, vocab.trie)
        for i, tok in enumerate(vocab.tokens):
            expected = tok != b"" and rx.fullmatch(prefix + tok, partial=True) is not None
            assert bool(allowed[i]) == expected, (prefix, i, tok)


def test_sentencepiece_byte_fallback_vocab():
    """Llama/SentencePiece style vocabulary (32k, '▁' for space, <0xNN> byte-fallback tokens).
    The tokenizer prepends a dummy space, so decoded text starts with one extra space."""
    regex = pytest.importorskip("regex")
    from tokenizers import Tokenizer
    try:
        tk = Tokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    except Exception as e:
        pytest.skip(f"cannot download tokenizer: {e}")
    toks = token_bytes(tk)
    assert len(toks) == 32000
    assert toks[3] == b"\x00" and toks[4] == b"\x01" and toks[0] == b""      # byte fallback, special
    for text in ["Hello, world!", "naïve café 日本語 😀", "  spaces\tand\nnewlines  ", '{"a": [1, 2.5e3, null]}']:
        got = b"".join(toks[i] for i in tk.encode(text, add_special_tokens=False).ids)
        assert got == b" " + text.encode("utf-8"), (text, got)
    vocab = Vocab(toks)
    pattern = r"[a-z]{2,5}( [a-z]{2,5})?"
    rx = regex.compile(pattern.encode())
    dfa = cd.compile_regex(pattern)
    for prefix in [b"", b"ab", b"abcde", b"abc ", b"abc de"]:
        state = cd.advance(dfa, dfa.start(), prefix)
        allowed = cd.mask_to_bool(cd.trie_mask(dfa, state, vocab.trie), vocab.size)
        for i, tok in enumerate(vocab.tokens):
            expected = tok != b"" and rx.fullmatch(prefix + tok, partial=True) is not None
            assert bool(allowed[i]) == expected, (prefix, i, tok)


def test_budget_guard_stays_safe_when_vocab_lacks_single_byte_tokens():
    """Regression: with no single-byte route from some states, the guard used to activate too late and
    leave an empty mask (DeadEnd) although max_new_tokens >= min_budget()."""
    from cdengine.budget import BudgetGuard
    vocab = Vocab([b"c", b"ab", b"ef", b"z"])
    dfa = cd.compile_regex(r"c|abefz")
    g = BudgetGuard(dfa, vocab)
    assert g.min_budget() == 1 and g.has_dead_states
    assert g.active(5)                        # active from the first step
    allowed = g.filter(dfa.start(), cd.mask_to_bool(cd.trie_mask(dfa, dfa.start(), vocab.trie), 4), 1)
    assert [vocab.tokens[i] for i in allowed.nonzero()[0]] == [b"c"]   # "ab" would strand the output


def test_completion_guarantee_for_a_recursive_grammar_with_the_model(tiny_model, tiny_vocab):
    """Greedy decoding with the guard: JSON finishes inside every budget that is large enough. (Sampled
    decoding is covered without the model below: with a random tiny model most draws are unsafe near the end
    and the exhaustive fallback over 50k tokens takes seconds per step.)"""
    import json
    from cdengine.cfg import Grammar, JSON_GRAMMAR
    from cdengine.hf import generate
    tok, model = tiny_model
    g = Grammar(JSON_GRAMMAR)
    for budget in (1, 4, 12):
        out = generate(model, tok, "JSON:", grammar=g, vocab=tiny_vocab, max_new_tokens=budget,
                       temperature=0.0, guarantee_completion=True)
        assert out.complete and out.steps <= budget, (budget, out.text)
        json.loads(out.text)


def test_grammar_guard_random_policy_always_finishes_in_budget():
    """Soundness without a model: a policy that picks uniformly among the SAFE allowed tokens always ends in an
    accepting state within the budget (every budget >= min_budget), and the safe set is never empty."""
    import json
    import random
    from cdengine.budget import GrammarBudgetGuard
    from cdengine.cfg import Grammar, JSON_GRAMMAR, NativeMatcher
    multi = [b'{"', b'":', b'",', b"[[", b"]]", b"},", b"true", b"null", b'"a', b'a"', b"12", b"e5", b"{}", b"[]"]
    tokens = [bytes([b]) for b in range(256)] + multi
    v = Vocab(tokens)
    g = Grammar(JSON_GRAMMAR)
    rng = random.Random(3)
    for budget in (1, 2, 3, 5, 8, 14):
        for _ in range(25):
            guard = GrammarBudgetGuard(g, v)
            m = NativeMatcher(g)
            assert guard.min_budget() <= budget
            text = b""
            for step in range(budget):
                allowed = m.mask(v)
                safe = guard.filter(allowed, budget - step - 1)
                assert safe.any(), (budget, step, text)
                t = rng.choice(list(np.flatnonzero(safe)))
                assert m.feed(tokens[t])
                guard.feed(tokens[t])
                text += tokens[t]
            assert m.accepting(), (budget, text)
            json.loads(text.decode("utf-8", "replace"))   # grammar is bytewise: strings may hold non-UTF-8 bytes


def test_grammar_guard_budget_too_small_and_missing_single_bytes(tiny_model, tiny_vocab):
    from cdengine.budget import GrammarBudgetGuard
    from cdengine.cfg import Grammar
    from cdengine.hf import generate
    tok, model = tiny_model
    g = Grammar('root = "abcdef" ;')
    with pytest.raises(ValueError):
        generate(model, tok, "x", grammar=g, vocab=tiny_vocab, max_new_tokens=5, guarantee_completion=True)
    class V:   # minimal stand-in: only .tokens is used by the constructor
        tokens = [b"ab", b"cd", b"ef"]
    with pytest.raises(ValueError):
        GrammarBudgetGuard(g, V())


def test_logits_processor_with_model_generate(tiny_model, tiny_vocab):
    """The engine as a LogitsProcessor inside transformers' own generate(): DFA, grammar, batch of 2."""
    import json
    import jsonschema
    import torch
    from transformers import LogitsProcessorList
    from cdengine.cfg import Grammar, JSON_GRAMMAR, Matcher
    from cdengine.hf_processor import ConstrainedLogitsProcessor
    tok, model = tiny_model
    tok.pad_token = tok.eos_token
    schema = {"type": "object", "properties": {"id": {"enum": [1, 22, 333]}, "ok": {"type": "boolean"}},
              "required": ["id", "ok"]}
    dfa = cd.compile_schema(schema)
    enc = tok(["Answer:", "Reply with json:"], return_tensors="pt", padding=True)
    for temp in (0.0, 1.0):
        proc = ConstrainedLogitsProcessor(tok, dfa=dfa, vocab=tiny_vocab)
        out = model.generate(**enc, logits_processor=LogitsProcessorList([proc]), max_new_tokens=40,
                             do_sample=temp > 0, temperature=temp if temp > 0 else None, top_k=0,
                             pad_token_id=tok.eos_token_id)
        for row in out[:, enc.input_ids.shape[1]:]:
            ids = [int(t) for t in row]
            if tok.eos_token_id in ids:
                ids = ids[:ids.index(tok.eos_token_id)]
            raw = b"".join(tiny_vocab.tokens[t] for t in ids)
            jsonschema.validate(json.loads(raw), schema)
    g = Grammar(JSON_GRAMMAR)
    proc = ConstrainedLogitsProcessor(tok, grammar=g, vocab=tiny_vocab)
    enc1 = tok("JSON:", return_tensors="pt")
    out = model.generate(**enc1, logits_processor=LogitsProcessorList([proc]), max_new_tokens=25, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    raw = b"".join(tiny_vocab.tokens[int(t)] for t in out[0, enc1.input_ids.shape[1]:] if int(t) != tok.eos_token_id)
    assert Matcher(g).feed(raw)
    with pytest.raises(RuntimeError):      # beam search reorders rows
        model.generate(**enc1, logits_processor=LogitsProcessorList([ConstrainedLogitsProcessor(tok, dfa=dfa, vocab=tiny_vocab)]),
                       max_new_tokens=10, num_beams=3, pad_token_id=tok.eos_token_id)
