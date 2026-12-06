"""Compare token-mask computation against xgrammar and llguidance on identical work.

For each grammar, the same list of valid token sequences (GPT-2 tokenization of valid
strings) is replayed through each engine. Timed: only the "give me the mask for the current
state" call. Pass 1 is cold (nothing cached); later passes are warm (median of per-pass
means). Compile time covers grammar -> ready matcher, single-threaded. Every engine must
accept every token of every sequence (accept failures are reported, not hidden).
A second, untimed check compares the *sets* of allowed tokens step by step.

Caveats that matter when reading results (see docs/BENCHMARKING.md):
 * Engines differ in what they precompute at compile time versus lazily; compile and cold
   columns have to be read together.
 * Output formats differ (ours: packed bytes copied out; others: int32 bitmask buffers).
 * JSON schema semantics are close but not identical across libraries; workload strings
   are valid under all three (compact JSON, schema key order).
first_use_ms = compile time + the entire cold pass: what a brand-new grammar costs before
steady state. Our engine computes masks lazily on first visit, the others precompute more
at compile time, so only this column compares like with like across engines.
Usage: python bench/bench_baselines.py [--passes 8] [--tokenizer openai-community/gpt2]
"""
import argparse
import json
import statistics
import time

import numpy as np

import cdengine as cd
from cdengine.vocab import Vocab
from common import environment, write_csv

PERSON = {"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 12}, "age": {"type": "integer"},
    "email": {"type": ["string", "null"], "maxLength": 20},
    "tags": {"type": "array", "items": {"type": "string", "maxLength": 5}, "minItems": 1, "maxItems": 3},
    "role": {"enum": ["admin", "user", "guest"]}, "active": {"type": "boolean"}},
    "required": ["name", "age", "tags", "role"]}

TREE = {"$defs": {"node": {"type": "object", "properties": {
            "label": {"type": "string"}, "v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
            "required": ["label", "v", "kids"]}}, "$ref": "#/$defs/node"}


def dumps(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False)

GRAMMARS = {
    "digits": ("regex", r"[0-9]+", ["7", "42", "123456", "9081726354", "1000000"]),
    "date": ("regex", r"[0-9]{4}-[0-9]{2}-[0-9]{2}", ["2024-12-05", "1999-01-31", "2030-07-14"]),
    "email": ("regex", r"[a-z0-9._]+@[a-z0-9.]+\.[a-z]{2,}",
              ["alice.smith@example.com", "bob99@mail.co.uk", "x@y.io", "dev.team_1@corp.example.org"]),
    "json_person": ("json", PERSON, [
        dumps({"name": "Alice", "age": 30, "email": "a@b.co", "tags": ["x", "yy"], "role": "admin", "active": True}),
        dumps({"name": "Bob Smith", "age": -7, "email": None, "tags": ["k"], "role": "guest"}),
        dumps({"name": "Chandra", "age": 41, "tags": ["go", "c++", "ml"], "role": "user", "active": False}),
        dumps({"name": "Zoe", "age": 0, "email": "zoe@x.org", "tags": ["a"], "role": "user"})]),
    "json_tree (recursive)": ("json_rec", TREE, [
        dumps({"label": "root", "v": 1, "kids": [{"label": "left leaf", "v": 2, "kids": []},
                                                {"label": "right", "v": 3, "kids": [{"label": "deep one", "v": -4, "kids": []}]}]}),
        dumps({"label": "a", "v": 0, "kids": [{"label": "b", "v": 5, "kids": [{"label": "c d", "v": 6, "kids": [
            {"label": "e", "v": 7, "kids": [{"label": "f g h", "v": 8, "kids": []}]}]}]}]}),
        dumps({"label": "lonely node with a longer label", "v": 10, "kids": []})]),
}


def bits_to_bool(words_u32: np.ndarray, v: int) -> np.ndarray:
    return np.unpackbits(words_u32.view(np.uint8), bitorder="little")[:v].astype(bool)


class Ours:
    name = "cdengine"

    def __init__(self, vocab, V):
        self.vocab, self.V = vocab, V

    def compile(self, kind, spec):
        self.recursive = kind == "json_rec"
        if self.recursive:
            from cdengine.cfg import NativeMatcher
            self.matcher = NativeMatcher(cd.compile_schema_grammar(spec))
            return
        self.dfa = cd.compile_regex(spec) if kind == "regex" else cd.compile_schema(spec)
        self.cache = cd.MaskCache(self.dfa, self.vocab.trie)

    def _replay_rec(self, seqs, want_masks):
        ns, n, fails, masks = 0, 0, 0, []
        for seq in seqs:
            self.matcher.reset()
            for tok in seq:
                t0 = time.perf_counter_ns()
                m = self.matcher._m.mask_cached(self.vocab.trie)   # packed bitset, like the DFA path
                ns += time.perf_counter_ns() - t0
                n += 1
                if want_masks:
                    masks.append(cd.mask_to_bool(m, self.V))
                if not (m[tok >> 3] >> (tok & 7)) & 1:
                    fails += 1
                    break
                self.matcher.feed(self.vocab.tokens[tok])
        return ns, n, fails, masks

    def replay(self, seqs, timed=True, want_masks=False):
        if self.recursive:
            return self._replay_rec(seqs, want_masks)
        ns, n, fails, masks = 0, 0, 0, []
        for seq in seqs:
            state = self.dfa.start()
            for tok in seq:
                t0 = time.perf_counter_ns()
                m = self.cache.get(state)
                ns += time.perf_counter_ns() - t0
                n += 1
                if want_masks:
                    masks.append(cd.mask_to_bool(m, self.V))
                if not (m[tok >> 3] >> (tok & 7)) & 1:
                    fails += 1
                    break
                state = cd.advance(self.dfa, state, self.vocab.tokens[tok])
        return ns, n, fails, masks


class XGrammar:
    name = "xgrammar"

    def __init__(self, hf_tok, V):
        import xgrammar as xgr
        self.xgr, self.V = xgr, V
        info = xgr.TokenizerInfo.from_huggingface(hf_tok, vocab_size=V)
        self.compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
        self.bm = xgr.allocate_token_bitmask(1, V)

    def compile(self, kind, spec):
        if kind == "regex":
            cg = self.compiler.compile_regex(spec)
        else:
            cg = self.compiler.compile_json_schema(spec, any_whitespace=False, separators=(",", ":"))
        self.matcher = self.xgr.GrammarMatcher(cg)

    def replay(self, seqs, timed=True, want_masks=False):
        ns, n, fails, masks = 0, 0, 0, []
        for seq in seqs:
            self.matcher.reset()
            for tok in seq:
                t0 = time.perf_counter_ns()
                self.matcher.fill_next_token_bitmask(self.bm)
                ns += time.perf_counter_ns() - t0
                n += 1
                if want_masks:
                    masks.append(bits_to_bool(self.bm.numpy()[0].view(np.uint32), self.V))
                if not self.matcher.accept_token(tok):
                    fails += 1
                    break
        return ns, n, fails, masks


class LLGuidance:
    name = "llguidance"

    def __init__(self, hf_tok, V):
        import llguidance
        import llguidance.hf
        import llguidance.numpy as lnp
        self.ll, self.lnp, self.V = llguidance, lnp, V
        self.tok = llguidance.hf.from_tokenizer(hf_tok)
        self.bm = lnp.allocate_token_bitmask(1, self.tok.vocab_size)

    def compile(self, kind, spec):
        if kind == "regex":
            g = self.ll.RegexCompiler().compile(spec)
        else:
            g = self.ll.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(json.dumps(spec))
        self.matcher = self.ll.LLMatcher(self.tok, g)
        err = self.matcher.get_error()
        if err:
            raise RuntimeError(f"llguidance rejected grammar: {err}")

    def replay(self, seqs, timed=True, want_masks=False):
        ns, n, fails, masks = 0, 0, 0, []
        for seq in seqs:
            self.matcher.reset()
            for tok in seq:
                t0 = time.perf_counter_ns()
                self.lnp.fill_next_token_bitmask(self.matcher, self.bm, 0)
                ns += time.perf_counter_ns() - t0
                n += 1
                if want_masks:
                    masks.append(bits_to_bool(self.bm[0].view(np.uint32), self.V))
                if not self.matcher.consume_token(tok):
                    fails += 1
                    break
        return ns, n, fails, masks


class OutlinesCore:
    """outlines-core (the Rust engine behind Outlines): Index built from a regex; schemas go through its own
    build_regex_from_schema. Recursive schemas are not supported by it, so those rows are skipped."""
    name = "outlines-core"

    def __init__(self, hf_tok, V, name):
        from outlines_core import Guide, Index, Vocabulary
        self.Guide, self.Index, self.V = Guide, Index, V
        self.vocab = Vocabulary.from_pretrained(name)
        self.buf = np.zeros((V + 31) // 32, dtype=np.int32)

    def compile(self, kind, spec):
        if kind == "json_rec":
            raise NotImplementedError("outlines-core has no recursive $ref support")
        if kind == "json":
            from outlines_core.json_schema import build_regex_from_schema
            spec = build_regex_from_schema(json.dumps(spec), whitespace_pattern="")
        self.guide = self.Guide(self.Index(spec, self.vocab))

    def replay(self, seqs, timed=True, want_masks=False):
        ns, n, fails, masks = 0, 0, 0, []
        for seq in seqs:
            self.guide.reset() if hasattr(self.guide, "reset") else None
            for tok in seq:
                t0 = time.perf_counter_ns()
                self.guide.write_mask_into(self.buf.ctypes.data, self.buf.size, 4)
                ns += time.perf_counter_ns() - t0
                n += 1
                if want_masks:
                    masks.append(bits_to_bool(self.buf.view(np.uint32), self.V))
                if not self.guide.accepts_tokens([tok]):
                    fails += 1
                    break
                self.guide.advance(tok, False)
        return ns, n, fails, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--tokenizer", default="openai-community/gpt2")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(args.tokenizer)
    vocab = Vocab.from_tokenizer(hf_tok)
    V, EOS = len(vocab.tokens), hf_tok.eos_token_id
    special = np.array([t == b"" for t in vocab.tokens])   # this engine never allows these
    engines = [Ours(vocab, V), XGrammar(hf_tok, V), LLGuidance(hf_tok, V), OutlinesCore(hf_tok, V, args.tokenizer)]
    env = environment()
    import importlib.metadata as md
    vers = {"cdengine": env["cdengine"], "xgrammar": md.version("xgrammar"),
            "llguidance": md.version("llguidance"), "outlines-core": md.version("outlines-core")}
    print(env["platform"], "cpus", env["cpu_count"], vers)

    rows = []
    for gname, (kind, spec, texts) in GRAMMARS.items():
        seqs = [hf_tok.encode(t) for t in texts]
        ntok = sum(len(s) for s in seqs)
        ref_masks = None
        for eng in engines:
            t0 = time.perf_counter()
            try:
                eng.compile(kind, spec)
            except NotImplementedError as e:
                print(f"{gname:12s} {eng.name:11s} skipped: {e}")
                continue
            compile_ms = (time.perf_counter() - t0) * 1000
            ns, n, fails, _ = eng.replay(seqs)                    # pass 1: cold
            cold = ns / n / 1000
            warm_means = []
            for _ in range(args.passes - 1):
                ns2, n2, fails2, _ = eng.replay(seqs)
                warm_means.append(ns2 / n2 / 1000)
            warm = statistics.median(warm_means)
            # untimed: allowed-token sets, compared with our engine's (EOS and empty-byte special tokens excluded)
            _, _, _, masks = eng.replay(seqs, want_masks=True)
            agree = total = 0
            if eng.name == "cdengine":
                ref_masks = masks
            else:
                for a, b in zip(ref_masks, masks):
                    a, b = a.copy(), b.copy()
                    a[EOS] = b[EOS] = False
                    a[special] = b[special] = False   # empty-byte (special) tokens: libraries differ by policy
                    total += 1
                    agree += bool((a == b).all())
            row = {"library": eng.name, "version": vers[eng.name], "grammar": gname,
                   "tokens_per_pass": ntok, "accept_failures": fails,
                   "compile_ms": round(compile_ms, 2), "cold_us_per_token": round(cold, 1),
                   "first_use_ms": round(compile_ms + ns / 1e6, 2),   # compile + whole cold pass
                   "warm_us_per_token": round(warm, 1),
                   "mask_sets_equal_to_cdengine": f"{agree}/{total}" if total else "-", **env}
            row["tokenizer"] = args.tokenizer
            row["vocab_size"] = V
            rows.append(row)
            print(f"{gname:12s} {eng.name:11s} compile={row['compile_ms']:9.1f}ms cold={cold:9.1f}us "
                  f"warm={warm:8.1f}us  fails={fails} sets_equal={row['mask_sets_equal_to_cdengine']}")
    write_csv(f"baselines_{args.tokenizer.replace('/', '_')}_{env['date']}.csv", rows)


if __name__ == "__main__":
    main()
