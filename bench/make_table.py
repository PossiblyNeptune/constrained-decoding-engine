"""Print markdown tables from results CSVs, so docs quote raw results.
Usage: python bench/make_table.py [masks|baselines]   (newest matching CSV)"""
import csv
import sys
from pathlib import Path

results = Path(__file__).resolve().parent.parent / "results"
which = sys.argv[1] if len(sys.argv) > 1 else "masks"
tok_filter = sys.argv[2] if len(sys.argv) > 2 else ""   # e.g. gpt2 or Qwen


def load(prefix):
    path = sorted(results.glob(f"{prefix}_*{tok_filter}*.csv"))[-1]
    return path, list(csv.DictReader(open(path)))


if which == "masks":
    path, rows = load("masks")
    r0 = rows[0]
    print(f"Source: `{path.name}` | tokenizer `{r0['tokenizer']}` ({r0['vocab_size']} tokens) | "
          f"{r0['platform']}, {r0['cpu_count']} vCPUs, Python {r0['python']}, {r0['date']}\n")
    print("| grammar | DFA states | naive med / max (us) | pointer trie med / max (us) | "
          "flat trie med / p90 / max (us) | cache hit (us) |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['grammar']} | {r['dfa_states']} | {r['naive_us']} / {r['naive_max_us']} | "
              f"{r['tree_us']} / {r['tree_max_us']} | {r['trie_us']} / {r['trie_p90_us']} / "
              f"{r['trie_max_us']} | {r['cache_hit_us']} |")
else:
    path, rows = load("baselines")
    r0 = rows[0]
    print(f"Source: `{path.name}` | tokenizer `{r0.get('tokenizer', 'openai-community/gpt2')}` | {r0['platform']}, {r0['cpu_count']} vCPUs, "
          f"Python {r0['python']}, {r0['date']}\n")
    print("| grammar | library (version) | compile (ms) | first use: compile + cold pass (ms) | "
          "cold (us/token) | warm (us/token) | allowed sets equal to ours |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['grammar']} ({r['tokens_per_pass']} tokens) | {r['library']} {r['version']} | "
              f"{r['compile_ms']} | {r['first_use_ms']} | {r['cold_us_per_token']} | "
              f"{r['warm_us_per_token']} | {r['mask_sets_equal_to_cdengine']} |")
