"""Mask-computation benchmark on a REAL tokenizer vocabulary.

Per grammar: compile time, then median per-state time of
  naive_mask (test every token), trie_mask_tree (pointer trie), trie_mask (flat trie, the
hot path) and a cache hit.
Times include the Python call and copying the packed mask out (about vocab/8 bytes),
identically for all three, so the ratios are meaningful; absolute numbers are
machine-specific. Output: results/masks_<tokenizer>_<date>.csv

Usage: python bench/bench_masks.py [--tokenizer openai-community/gpt2] [--max-states 200]
"""
import argparse
import statistics
import time
from collections import deque

import cdengine as cd
from cdengine.vocab import Vocab
from common import environment, write_csv

PERSON = {"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 12}, "age": {"type": "integer"},
    "email": {"type": ["string", "null"], "maxLength": 20},
    "tags": {"type": "array", "items": {"type": "string", "maxLength": 5}, "minItems": 1, "maxItems": 3},
    "role": {"enum": ["admin", "user", "guest"]}, "active": {"type": "boolean"}},
    "required": ["name", "age", "tags", "role"]}

GRAMMARS = {
    "digits": lambda: cd.compile_regex(r"[0-9]+"),
    "date": lambda: cd.compile_regex(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
    "email": lambda: cd.compile_regex(r"[a-z0-9._]+@[a-z0-9.]+\.[a-z]{2,}"),
    "json_person": lambda: cd.compile_schema(PERSON),
    "json_person_ws": lambda: cd.compile_schema(PERSON, whitespace="[ ]?"),
}


def bfs_states(dfa, limit):
    seen, order, q = {dfa.start()}, [], deque([dfa.start()])
    while q and len(order) < limit:
        s = q.popleft()
        order.append(s)
        for _, t in dfa.edges(s):
            if t not in seen:
                seen.add(t)
                q.append(t)
    return order


def median_us(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return statistics.median(ts) / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="openai-community/gpt2")
    ap.add_argument("--max-states", type=int, default=200)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    vocab = Vocab.from_tokenizer(Tokenizer.from_pretrained(args.tokenizer))
    env = environment()
    print(f"tokenizer={args.tokenizer} vocab_size={vocab.size}  {env['platform']}  cpus={env['cpu_count']}")
    rows = []
    for name, build in GRAMMARS.items():
        t0 = time.perf_counter()
        dfa = build()
        compile_ms = (time.perf_counter() - t0) * 1000
        states = bfs_states(dfa, args.max_states)
        cache = cd.MaskCache(dfa, vocab.trie)
        for s in states:
            cache.get(s)  # prime
        naive_all = [median_us(lambda s=s: cd.naive_mask(dfa, s, vocab.trie), 3) for s in states]
        tree_all = [median_us(lambda s=s: cd.trie_mask_tree(dfa, s, vocab.trie), 5) for s in states]
        trie_all = [median_us(lambda s=s: cd.trie_mask(dfa, s, vocab.trie), 15) for s in states]
        hit_all = [median_us(lambda s=s: cache.get(s), 200) for s in states]
        naive, trie, hit = (statistics.median(x) for x in (naive_all, trie_all, hit_all))
        tree = statistics.median(tree_all)
        p90 = lambda xs: sorted(xs)[min(len(xs) - 1, int(0.9 * len(xs)))]
        row = {"tokenizer": args.tokenizer, "vocab_size": vocab.size, "grammar": name,
               "dfa_states": dfa.num_states(), "states_timed": len(states),
               "compile_ms": round(compile_ms, 2), "naive_us": round(naive, 1),
               "naive_p90_us": round(p90(naive_all), 1), "naive_max_us": round(max(naive_all), 1),
               "tree_us": round(tree, 1), "tree_p90_us": round(p90(tree_all), 1),
               "tree_max_us": round(max(tree_all), 1),
               "trie_us": round(trie, 1), "trie_p90_us": round(p90(trie_all), 1),
               "trie_max_us": round(max(trie_all), 1), "cache_hit_us": round(hit, 1),
               "trie_speedup_x": round(naive / trie, 1),
               "cache_mem_kib": round(cache.memory_bytes() / 1024, 1), **env}
        rows.append(row)
        print(f"{name:15s} states={row['dfa_states']:5d} compile={row['compile_ms']:8.1f}ms "
              f"naive med={row['naive_us']:7.1f} max={row['naive_max_us']:7.1f} | "
              f"tree med={row['tree_us']:7.1f} max={row['tree_max_us']:8.1f} | "
              f"flat med={row['trie_us']:6.1f} p90={row['trie_p90_us']:6.1f} max={row['trie_max_us']:7.1f} (us) "
              f"hit={row['cache_hit_us']:.1f}")
    tag = args.tokenizer.replace("/", "_")
    write_csv(f"masks_{tag}_{env['date']}.csv", rows)


if __name__ == "__main__":
    main()
