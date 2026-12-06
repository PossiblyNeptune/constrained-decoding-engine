"""Token-mask timing for recursive grammars (JSON grammar) on a real tokenizer vocabulary.

Per position of a JSON document (one mask per byte, then the byte is fed), times:
  * the pure-Python reference matcher (skipped with --no-reference; it is very slow on big vocabularies)
  * the C++ matcher's plain trie walk
  * the C++ matcher's kernel-cached masks: pass 1 (empty cache), pass 2 (same document again, warm),
    pass 3 (a DIFFERENT document on the warm cache: new documents hit some states for the first time)
Every cached mask is asserted equal to the plain walk (and to the reference when it runs).
Output: results/cfg_<tokenizer>_<date>.csv

Usage: python bench/bench_cfg.py [--tokenizer openai-community/gpt2] [--no-reference]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment, write_csv  # noqa: E402

from cdengine.cfg import Grammar, JSON_GRAMMAR, Matcher, NativeMatcher, _Trie  # noqa: E402
from cdengine.vocab import Vocab  # noqa: E402

DOC1 = b'{"name": "Ada", "tags": ["x", [1, 2, {"deep": [true, null]}]], "n": -12.5}'
DOC2 = b'[{"id": 17, "title": "Second document, with longer text", "ok": false}, {"id": -3, "t": [[], {}], "z": 1e5}]'


def stats(xs):
    xs = sorted(xs)
    return (round(statistics.median(xs), 3), round(xs[int(0.9 * (len(xs) - 1))], 3), round(xs[-1], 3))


def walk(mk_mask, feed, doc, check=None):
    times = []
    for b in doc:
        t0 = time.perf_counter()
        mask = mk_mask()
        times.append((time.perf_counter() - t0) * 1e3)
        if check is not None:
            assert (mask == check()).all()
        assert feed(bytes([b]))
    return times


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="openai-community/gpt2")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="kernel-walk threads (0 = library default); non-default values are part of the output file name")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    vocab = Vocab.from_tokenizer(AutoTokenizer.from_pretrained(a.tokenizer))
    t0 = time.perf_counter(); g = Grammar(JSON_GRAMMAR); compile_ms = (time.perf_counter() - t0) * 1e3
    row = dict(environment(), tokenizer=a.tokenizer, vocab_size=vocab.size, grammar="json (recursive)",
               doc1_bytes=len(DOC1), doc2_bytes=len(DOC2), compile_ms=round(compile_ms, 1))

    ref_trie = ref = None
    if not a.no_reference:
        t0 = time.perf_counter(); ref_trie = _Trie(vocab.tokens); row["python_trie_build_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        ref = Matcher(g)
        t = walk(lambda: ref.mask(vocab.tokens, ref_trie), ref.feed, DOC1)
        row["python_ms_median"], row["python_ms_p90"], row["python_ms_max"] = stats(t)

    plain = NativeMatcher(g)
    ref2 = Matcher(g) if ref is not None else None
    check = (lambda: ref2.mask(vocab.tokens, ref_trie)) if ref2 is not None else None
    feed2 = (lambda d: plain.feed(d) and ref2.feed(d)) if ref2 is not None else plain.feed
    t = walk(lambda: plain.mask(vocab, cached=False), feed2, DOC1, check)
    row["plain_ms_median"], row["plain_ms_p90"], row["plain_ms_max"] = stats(t)

    cm = NativeMatcher(g)
    if a.threads:
        cm.set_threads(a.threads)
    row["kernel_threads"] = a.threads or "default"
    oracle = NativeMatcher(g)
    for name, doc in (("cold", DOC1), ("warm_same_doc", DOC1), ("warm_new_doc", DOC2)):
        cm.reset(); oracle.reset()
        t = walk(lambda: cm.mask(vocab, cached=True), lambda d: cm.feed(d) and oracle.feed(d), doc,
                 lambda: oracle.mask(vocab, cached=False))
        assert cm.accepting()
        row[f"cached_{name}_ms_median"], row[f"cached_{name}_ms_p90"], row[f"cached_{name}_ms_max"] = stats(t)
    entries, hits, misses, frontier = cm.cache_stats()
    row.update(cache_entries=entries, cache_hits=hits, cache_misses=misses, frontier_nodes_total=frontier)
    suffix = f"_t{a.threads}" if a.threads else ""
    write_csv(f"cfg_{a.tokenizer.replace('/', '_')}_{row['date']}{suffix}.csv", [row])
    print({k: v for k, v in row.items() if k not in ("platform",)})
