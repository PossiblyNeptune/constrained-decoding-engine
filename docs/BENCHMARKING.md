# Benchmarking plan

Rules: same machine, same model, same tokenizer, same grammars, warmed up,
multiple runs, report median and spread. Do not claim a win without a table.

## Metrics

1. **Mask time per step** (us): the core metric. Measure on the CPU only,
   isolated from the model.
2. **End-to-end tokens/sec** with and without constraints.
3. **Validity rate** (should be 100% by construction; any failure is a bug).
4. **Task accuracy** where the constraint changes quality (e.g. puzzles).
5. **Memory** for cached masks and automata.
6. **Grammar compile time** (one-off cost, often ignored but real).

## Comparison targets

Outlines, XGrammar, llguidance, llama.cpp GBNF grammars. Install each in a
separate venv to avoid dependency conflicts. Record versions and commit hashes.

## Grammars to test

- Simple regex (digits, dates)
- JSON schema: flat object, nested object, array of objects, enum-heavy
- A real function-calling schema
- A SQL subset (stage 4+)

## Honest-reporting checklist

- [ ] Hardware, OS, compiler flags recorded
- [ ] Baseline versions pinned
- [ ] Includes cases where you lose
- [ ] Synthetic-vocab numbers labelled as synthetic
- [ ] Raw results saved in `results/` (CSV) with the script that made them

## Results so far

All numbers below come from the CSVs in `results/`, produced by the scripts in `bench/`. They
were measured on a **shared 4-vCPU Linux VM, single run each, not on your own hardware**, and
include Python call overhead plus copying the packed mask (about 6 KB). Treat the ratios as
indicative and re-run on your machine (`python bench/bench_masks.py`) before quoting anything.

### Mask computation on the real GPT-2 vocabulary

Source: `masks_openai-community_gpt2_2026-12-05.csv` | tokenizer `openai-community/gpt2` (50257 tokens) | Linux-6.8.0-149-generic-x86_64-with-glibc2.35, 4 vCPUs, Python 3.10.12, 2026-12-05

| grammar | DFA states | naive med / max (us) | pointer trie med / max (us) | flat trie med / p90 / max (us) | cache hit (us) |
|---|---|---|---|---|---|
| digits | 2 | 277.2 / 282.0 | 25.6 / 30.7 | 8.1 / 8.1 / 8.1 | 0.8 |
| date | 11 | 268.9 / 326.8 | 2.1 / 34.5 | 3.8 / 8.1 / 8.2 | 0.8 |
| email | 7 | 593.6 / 614.6 | 919.0 / 953.9 | 154.6 / 160.3 / 160.3 | 0.8 |
| json_person | 751 | 252.7 / 1089.8 | 3.0 / 5065.2 | 3.3 / 33.2 / 873.9 | 0.8 |
| json_person_ws | 781 | 257.5 / 1098.4 | 3.0 / 5039.1 | 3.3 / 33.1 / 875.2 | 0.8 |

How to read it: `naive` tests every token; `pointer trie` is the first implementation;
`flat trie` is the current hot path; `cache hit` is serving an already computed mask.
Medians are over up to 200 automaton states visited in breadth-first order; max is the slowest
such state.

What it shows (and does not):

- **A cache hit is about 0.8 us. Computing a mask took about 3 us (heavily pruned states) to
  about 0.9 ms (worst state seen) with the flat trie, and about 250 us to 1.1 ms with the naive
  scan.** With a cache the steady-state mask cost is negligible; what matters is the cost of
  each state's first visit.
- **The first trie implementation was not a clear win.** On the `email` grammar, where most
  tokens stay viable, the pointer trie was slower than the naive scan, and its worst
  `json_person` state (inside a free-text string) took about 5 ms against about 1.1 ms for naive.
- **The flat (depth-first array) trie fixed the worst cases**: `email` is about 4x faster than
  naive and the worst `json_person` state is about 20 percent faster than naive and about
  6x faster than the pointer trie.
- **It is not best everywhere.** In the most prune-heavy states (`date`), the pointer trie's
  median is lower (2.1 vs 3.8 us). Both are far below the naive 270 us.
- Only 2 to 781 states per grammar and one tokenizer. This says nothing yet about larger
  vocabularies (about 150k tokens) or about grammars with hundreds of thousands of states.

### Synthetic vocabulary (regression check only)

`./build/bench_mask`, 100,000 random tokens, raw output in `results/bench_mask_synthetic_2026-12-05.txt` (Release build, shared VM):
`[0-9]+` naive 1169 us, pointer trie 64 us, flat 34 us; `[a-z0-9]+` naive 2024 us, pointer trie 20317 us, flat 1560 us;
`[a-z0-9 ]+` naive 1925 us, pointer trie 21489 us, flat 1635 us. Random tokens are not representative of a real vocabulary,
and an earlier run of the same binary gave somewhat different figures (e.g. 16332 us for the pointer trie on `[a-z0-9]+`).

### End-to-end generation

Source: `generate_sshleifer_tiny-gpt2_2026-12-05.csv` | model `sshleifer/tiny-gpt2` (random weights, 2-dim hidden: forward pass is nearly free) | Linux-6.8.0-149-generic-x86_64-with-glibc2.35, 4 vCPUs | 40 runs per case

| case | tokens | tokens/s | mask share of time | mask us/token | outputs complete |
|---|---|---|---|---|---|
| unconstrained | 1920 | 343.2 | 0.0% | 0 | - |
| date_regex | 248 | 292.4 | 1.8% | 63.3 | 100.0% |
| json_schema | 953 | 325.9 | 2.1% | 63.3 | 100.0% |

Constrained generation runs at roughly 85 to 95 percent of unconstrained speed here, and masking
is about 2 percent of total time. With a random 2-dimensional model the forward pass costs almost
nothing, so this mostly measures the loop's own overhead. **It says nothing about a real model.**
A real-model run is below. Applying the mask as a cached
additive array instead of `np.where` costs 13.5 us instead of 233 us at width 50257, and 35 us instead of 755 us at width 151665
(`bench/bench_apply.py`, `results/apply_mask_2026-12-05.csv`, medians of 400 runs).

### Real model (Qwen2.5-0.5B, CPU)

`bench/bench_generate.py --model Qwen/Qwen2.5-0.5B --runs 4 --max-new-tokens 24`, `results/generate_Qwen_Qwen2.5-0.5B_2026-12-05.csv`. Agent VM: 4 shared vCPUs, no GPU,
fp32 weights, greedy decoding, KV cache.

| case | tokens generated (4 runs) | tokens/s | mask time per token | mask share of time | runs ending in a full match |
|---|---|---|---|---|---|
| unconstrained | 96 | 8.0 | - | - | - |
| date regex `[0-9]{4}-[0-9]{2}-[0-9]{2}` | 40 | 7.3 | 282 us | 0.2% | 100% |
| JSON schema (3 fields) | 86 | 7.9 | 505 us | 0.4% | 100% |

The forward pass costs about 125 ms per token on this CPU, so masking (0.3 to 0.5 ms per token, including the first visit to each state) is a fraction of
a percent of generation time, and constrained throughput is within noise of unconstrained (the date case ends after 10 tokens, so prompt processing weighs more in its
rate). This is a CPU-only, tiny-sample run; on a GPU the forward pass would be much faster and the mask share larger, which is what overlapping the mask
computation with the forward pass (roadmap stage 7) is for. Output quality was not measured; the engine guarantees validity, not usefulness.

### Does constraining change validity? (Qwen2.5-0.5B base, sampled at temperature 1.0)

`bench/bench_validity.py`, 8 seeds per case, 40 to 48 new tokens, every output saved in `results/validity_*.jsonl`. A text counts as valid if its first line
parses as JSON and validates against the person schema (`jsonschema`). The unconstrained model is cut at the first newline because the few-shot prompt makes it
continue with more examples.

| prompt | unconstrained valid | constrained valid |
|---|---|---|
| one-shot (an example in the prompt) | 8 / 8 | 8 / 8 |
| zero-shot (instruction only) | 0 / 8 | 8 / 8 |

Reading it: with an example the small model already copies the format, so the constraint changes nothing for this easy schema; without one, none of the 8
unconstrained samples were valid (Python-style lists, different keys, extra prose) and every constrained sample was. The "validity" definition favours neither side
except through the newline cut, but 8 seeds on one model, one schema and two prompts is a small sample and says nothing about quality: constrained outputs can be valid
and still odd (for example an empty or garbled hobby string; the schema allows it).

### Recursive grammar matchers (Python reference and C++)

Bench: `bench/bench_cfg.py`, `results/cfg_openai-community_gpt2_2026-12-06.csv` (GPT-2, 50,257 tokens) and `results/cfg_Qwen_Qwen2.5-0.5B_2026-12-06.csv`
(Qwen2.5, 151,665 tokens; the Python reference was skipped there, it is too slow). JSON grammar, a 74-byte nested document ("doc 1") and a different 108-byte
one ("doc 2"), one mask per byte, ms per mask (median / p90 / max). Every cached mask is asserted equal to the plain walk, and on GPT-2 to the Python reference.

| matcher | GPT-2 | Qwen2.5 |
|---|---|---|
| Python reference (doc 1) | 88.808 / 1140.203 / 1168.84 | not run |
| C++ plain trie walk (doc 1) | 1.331 / 33.877 / 42.214 | 1.966 / 99.551 / 114.408 |
| C++ kernel cache, cold (doc 1) | 0.114 / 1.336 / 40.891 | 0.416 / 2.017 / 105.038 |
| C++ kernel cache, warm, same doc | 0.094 / 1.204 / 1.324 | 0.197 / 1.172 / 1.932 |
| C++ kernel cache, warm, new doc 2 | 0.113 / 1.228 / 1.299 | 0.445 / 1.098 / 1.93 |

The reference is orders of magnitude slower than the DFA path and exists as an oracle. The C++ plain walk is about 67x faster than it at the median and
34x at p90 on GPT-2. The Python figures varied by 2x between runs on this shared VM (earlier runs: 45 to 93 ms median), so these ratios are orders of magnitude.
Not compared to xgrammar or llguidance on recursive grammars except through the schema comparison below.

**Kernel cache (`mask_cached`, the default in `NativeMatcher.mask`).** Tokens whose fate does not depend on the parser stack are classified once per
"kernel" (the set of (production, dot, began-at-this-position) triples of the current Earley set, parser-stack origins dropped): walking the trie with every older item given a sentinel
origin, a token is allowed regardless of the stack if it stays alive and no item completes past the current frame, rejected regardless if it dies
without such a completion, and otherwise its trie subtree is re-walked with the real state. The cold row's max is the first visit to a string state
(about 20 ms on GPT-2 and 64 ms on Qwen). 47 kernels were cached for the two GPT-2 documents (209 hits, 47 misses). The new document costs
about the same as the warm one on this grammar because both reuse the same few kernels; this is one grammar and two documents, so read it as order of magnitude.
The cache only works when loops do not cascade completions: JSON strings/numbers/whitespace are written as `/regex/` atoms (inlined DFAs) because the
EBNF `x*` form made every character look like a stack pop and left most of the vocabulary "uncertain" (the first version of the cache, evaluating uncertain tokens one by one, measured a warm p90 of 77 ms, slower than the plain walk; frontier subtree walks plus the regex atoms fixed that).
An independent review found that the first cache key (without the began-at-this-position bit) could make two different states share one wrong entry; fixed with
regression tests (docs/VERIFICATION.md). Single runs, shared 4-vCPU VM.

### Second tokenizer: Qwen2.5 (151,665 tokens, byte-level BPE)

Everything above used GPT-2 (50,257 tokens). Same scripts with `--tokenizer Qwen/Qwen2.5-0.5B`:

Mask computation (`bench/bench_masks.py`):

Source: `masks_Qwen_Qwen2.5-0.5B_2026-12-05.csv` | tokenizer `Qwen/Qwen2.5-0.5B` (151665 tokens) | Linux-6.8.0-149-generic-x86_64-with-glibc2.35, 4 vCPUs, Python 3.10.12, 2026-12-05

| grammar | DFA states | naive med / max (us) | pointer trie med / max (us) | flat trie med / p90 / max (us) | cache hit (us) |
|---|---|---|---|---|---|
| digits | 2 | 861.5 / 922.1 | 2.8 / 2.9 | 4.2 / 4.2 / 4.2 | 1.3 |
| date | 11 | 830.9 / 878.2 | 2.5 / 2.6 | 4.2 / 4.8 / 4.8 | 1.4 |
| email | 7 | 1706.9 / 1949.4 | 2605.6 / 5004.7 | 347.2 / 410.6 / 410.6 | 1.3 |
| json_person | 751 | 884.1 / 3502.9 | 4.7 / 35360.4 | 4.8 / 91.5 / 2785.1 | 1.3 |
| json_person_ws | 781 | 845.4 / 3312.7 | 4.7 / 35812.1 | 4.9 / 73.9 / 2811.8 | 1.4 |

Comparison with the other libraries (`bench/bench_baselines.py --tokenizer Qwen/Qwen2.5-0.5B`, 6 passes). "Allowed sets equal" now also
ignores the 14 empty-byte special tokens (see below):

Source: `baselines_Qwen_Qwen2.5-0.5B_2026-12-05.csv` | tokenizer `Qwen/Qwen2.5-0.5B` | Linux-6.8.0-149-generic-x86_64-with-glibc2.35, 4 vCPUs, Python 3.10.12, 2026-12-05

| grammar | library (version) | compile (ms) | first use: compile + cold pass (ms) | cold (us/token) | warm (us/token) | allowed sets equal to ours |
|---|---|---|---|---|---|---|
| digits (26 tokens) | cdengine 0.0.1 | 0.08 | 0.17 | 3.5 | 1.3 | - |
| digits (26 tokens) | xgrammar 0.2.9 | 0.43 | 0.65 | 8.2 | 2.9 | 26/26 |
| digits (26 tokens) | llguidance 1.9.1 | 3.03 | 3.5 | 18.3 | 10.2 | 26/26 |
| date (30 tokens) | cdengine 0.0.1 | 0.11 | 0.23 | 4.2 | 1.6 | - |
| date (30 tokens) | xgrammar 0.2.9 | 0.38 | 0.5 | 3.9 | 3.1 | 30/30 |
| date (30 tokens) | llguidance 1.9.1 | 2.79 | 5.97 | 106.2 | 13.9 | 30/30 |
| email (23 tokens) | cdengine 0.0.1 | 0.14 | 2.1 | 85.1 | 1.4 | - |
| email (23 tokens) | xgrammar 0.2.9 | 22.0 | 23.36 | 59.4 | 35.5 | 23/23 |
| email (23 tokens) | llguidance 1.9.1 | 2.92 | 9.71 | 295.0 | 278.3 | 23/23 |
| json_person (107 tokens) | cdengine 0.0.1 | 25.95 | 81.44 | 518.6 | 2.1 | - |
| json_person (107 tokens) | xgrammar 0.2.9 | 37.95 | 42.31 | 40.8 | 38.3 | 68/107 |
| json_person (107 tokens) | llguidance 1.9.1 | 2.51 | 65.85 | 592.0 | 576.6 | 39/107 |
| json_tree (recursive) (126 tokens) | cdengine 0.0.1 | 5.47 | 429.09 | 3362.1 | 3.6 | - |
| json_tree (recursive) (126 tokens) | xgrammar 0.2.9 | 38.81 | 40.85 | 16.1 | 13.7 | 125/126 |
| json_tree (recursive) (126 tokens) | llguidance 1.9.1 | 1.97 | 6.37 | 34.9 | 28.3 | 60/126 |

What it adds: the allowed-token sets of this engine equal those of xgrammar and llguidance on every step of the three regex grammars with this
vocabulary as well (79 of 79 steps each, `tests/test_vs_baselines.py` runs both tokenizers), and the full-vocabulary mask equals the `regex`
oracle (`tests/test_vocab_hf.py`). On the recursive schema xgrammar agrees on 125 of 126 steps, the same single `-0` difference as under GPT-2.
An earlier run of this comparison showed only 94 of 126: I investigated, and 31 of the 32 differing steps differ *only* on special tokens
(14 tokens such as `<|im_start|>` whose byte string is empty). This engine never allows them (it treats them as control tokens; only EOS is
allowed, and only in accepting states), xgrammar allows 13 of them inside strings. That is a policy difference, not a grammar error, and the
comparison now excludes empty-byte tokens. On `json_person` the sets differ as under GPT-2 (xgrammar 68/107, llguidance 39/107). The weak spot grows with the vocabulary: first use of the
recursive schema is 429 ms here (compile 5.5 ms plus 3.4 ms per token while states are first visited) against 41 ms for xgrammar and 6 ms for llguidance. The per-mask cost scales with vocabulary size: the flat trie's `email` first visit is 347 us here,
and the worst `json_person` mask is 2.8 ms (p90 91 us). Single run, noisy VM.

### Parallel precompute of all state masks (`MaskCache.precompute`)

Bench: `bench/bench_precompute.py`, `results/precompute_gpt2_2026-12-05.csv`. Computes every DFA state's mask over the full GPT-2 vocabulary, in a
fresh cache, with 1, 2 and 4 threads (masks asserted identical across thread counts):

| grammar | DFA states | threads | all-state mask time, median (min..max of 5 runs), ms |
|---|---|---|---|
| json_person | 751 | 1 | 36.8 (35.8..37.1) |
| json_person | 751 | 2 | 18.4 (18.1..20.2) |
| json_person | 751 | 4 | 12.5 (12.4..14.3) |
| email | 7 | 1 | 1.1 (1.1..1.2) |
| email | 7 | 2 | 0.7 (0.7..0.8) |
| email | 7 | 4 | 0.7 (0.6..0.8) |

On this 4-vCPU shared VM, 4 threads take the `json_person` fill from about 37 ms to about 12.5 ms (about 3x). Single thread, the fill is the same work as the
cold pass in the comparison below, so a fair "compile + precompute" first-use figure for `json_person` is about 25 ms + 12.5 ms = 37 ms here, against
about 14 ms for xgrammar (not re-measured with this setting in the comparison table, which uses lazy masks). Only the DFA path has this; the Earley path
has no fixed state set to precompute.

### Comparison with xgrammar and llguidance (stage 6, first pass)

Same tokenizer (GPT-2), same valid token sequences replayed through each engine, only the
"mask for the current state" call timed, single-threaded compile. Harness: `bench/bench_baselines.py`.
`json_tree (recursive)` is a schema with a self-referencing `$ref` and an unbounded string field; this engine
handles it with `compile_schema_grammar` and the Earley matcher, the others with their native JSON-schema support.

Source: `baselines_gpt2_2026-12-05.csv` | GPT-2 tokenizer | Linux-6.8.0-149-generic-x86_64-with-glibc2.35, 4 vCPUs, Python 3.10.12, 2026-12-05

| grammar | library (version) | compile (ms) | first use: compile + cold pass (ms) | cold (us/token) | warm (us/token) | allowed sets equal to ours |
|---|---|---|---|---|---|---|
| digits (11 tokens) | cdengine 0.0.1 | 0.08 | 0.12 | 4.2 | 0.8 | - |
| digits (11 tokens) | xgrammar 0.2.9 | 0.52 | 0.64 | 11.1 | 4.3 | 11/11 |
| digits (11 tokens) | llguidance 1.9.1 | 2.9 | 3.21 | 28.2 | 13.7 | 11/11 |
| date (17 tokens) | cdengine 0.0.1 | 0.12 | 0.18 | 3.8 | 0.8 | - |
| date (17 tokens) | xgrammar 0.2.9 | 0.76 | 1.04 | 16.8 | 16.9 | 17/17 |
| date (17 tokens) | llguidance 1.9.1 | 2.94 | 5.75 | 165.3 | 18.6 | 17/17 |
| email (34 tokens) | cdengine 0.0.1 | 0.14 | 1.21 | 31.5 | 0.8 | - |
| email (34 tokens) | xgrammar 0.2.9 | 8.99 | 9.24 | 7.3 | 6.4 | 34/34 |
| email (34 tokens) | llguidance 1.9.1 | 2.82 | 7.28 | 131.2 | 124.6 | 34/34 |
| json_person (108 tokens) | cdengine 0.0.1 | 25.04 | 42.16 | 158.5 | 1.0 | - |
| json_person (108 tokens) | xgrammar 0.2.9 | 13.12 | 14.0 | 8.2 | 7.3 | 68/108 |
| json_person (108 tokens) | llguidance 1.9.1 | 2.16 | 24.15 | 203.6 | 181.6 | 37/108 |
| json_tree (recursive) (126 tokens) | cdengine 0.0.1 | 5.97 | 147.69 | 1124.8 | 2.0 | - |
| json_tree (recursive) (126 tokens) | xgrammar 0.2.9 | 10.45 | 11.1 | 5.2 | 4.7 | 125/126 |
| json_tree (recursive) (126 tokens) | llguidance 1.9.1 | 2.05 | 5.17 | 24.7 | 21.6 | 59/126 |

"First use" is compile time plus the whole cold pass: what a brand-new grammar costs before steady state.
"Warm" is the median over later passes that replay the *same* texts, so every state is already cached for this
engine (new texts would hit some uncached states). Read both columns: engines trade compile-time work against
per-token work differently. Run-to-run variation on this shared VM is large (the same benchmark gave warm
0.5 us and 0.8 us for the same regex grammar in two runs); treat differences under about 2x as noise.

What it supports:

- **Correctness cross-check.** On all three regex grammars, both libraries allow exactly the same
  tokens as this engine at every step (62 of 62 steps each; EOS excluded). This is a test
  (`tests/test_vs_baselines.py`). It is evidence for the regex compiler and masks, within one tokenizer
  and short sequences. On the recursive schema xgrammar agrees on 125 of 126 steps; the one difference is that
  this engine allows `-0` as an integer (valid JSON, `json.loads` reads it as 0) and xgrammar does not.
- **Steady state.** Warm masks cost about 0.8 to 1.0 us here on the regex and non-recursive JSON grammars and about 2 us on the
  recursive schema, against 4 to 17 us (xgrammar) and 14 to 182 us (llguidance). This is **not a like-for-like win**: the
  per-state mask is cached here and returned as a packed bitset, the others maintain a parser and fill a preallocated buffer,
  and for the recursive case the warm number counts only states already seen.
- **Where this engine loses.** First use of a new grammar. `json_person`: 25.0 ms to compile versus 13.1 (xgrammar) and 2.2 (llguidance),
  and first use 42 ms versus 14 and 24. `json_tree (recursive)`: first use **148 ms versus 11 ms (xgrammar) and 5 ms (llguidance)**, because
  the first visit to each state costs about 1.1 ms per token on average (free-text string states have around 50k allowed tokens
  to classify). On `email` and `digits` the cold mask of xgrammar is faster than ours at some steps (7.3 vs 31.5 us on `email`),
  though ours still has the smallest first-use total there because its compile is nearly free.
- **JSON-schema masks differ between all three libraries, and the differences are not bugs in a single
  engine.** Observed with these versions and settings:
  - xgrammar 0.2.9: for a string with `maxLength`, the mask allows raw control characters (not valid
    JSON) and rejects backslash escapes; without `maxLength`, it behaves correctly.
  - llguidance 1.9.1: where the next bytes are forced, its mask is narrower than the set of tokens that
    keep the output valid. At the start it allows only the token `{"`, though feeding `{` then `"` is also
    accepted. It also excludes DEL and the `\/` escape in strings, which JSON allows (the last two from an earlier diff
    of mask sets, not re-checked in the latest run).
  - This engine follows the JSON grammar exactly for its supported subset (valid UTF-8, all escapes,
    no raw control characters), tested with `jsonschema`.

Limits of this comparison: one tokenizer, three regex grammars, one non-recursive schema and one recursive schema,
workloads of 11 to 126 tokens, a single run on a shared 4-vCPU VM, the other libraries used with default settings and not
tuned, and no grammars with the large nesting or alternation counts they are built for.

### Outlines (outlines-core 0.2.14), GPT-2, single run

Added 2026-12-06 with `bench/bench_baselines.py` (raw: `results/baselines_openai-community_gpt2_2026-12-06.csv`; this run also re-measured the other libraries, so its numbers differ slightly from the tables above). `outlines-core` is the Rust engine under Outlines, not the full Outlines package, and its `Guide.write_mask_into` is what is timed. Warm microseconds per mask:

| grammar | cdengine | xgrammar | llguidance | outlines-core |
|---|---|---|---|---|
| digits | 0.7 | 4.2 | 14.1 | 5.2 |
| date | 0.8 | 15.6 | 18.5 | 3.4 |
| email | 0.8 | 6.4 | 125.6 | 36.4 |
| json_person | 1.0 | 7.0 | 178.3 | 39.6 |
| json_tree (recursive) | 2.2 | 4.7 | 20.5 | not supported (no recursive `$ref`) |

Compile time for json_person was 546 ms in outlines-core (its index is built eagerly) against 26 ms for ours, 13 ms xgrammar, 3.5 ms llguidance. These are not like-for-like (different languages, bindings, special-token policy, schema-to-regex translations), single runs on a noisy shared VM.

Correctness observation: on the `email` regex outlines-core refused a valid token in 2 of 4 sequences (`.` after `bob99@mail.co`, and after `...@corp.example`), although `regex.fullmatch` accepts both strings; its masks matched ours on 24/32 steps. Reproduced standalone with `bench/check_outlines_core_email.py` (`results/outlines_core_email_check_2026-12-06.txt`). It also reproduces on `Index.get_allowed_tokens` alone (not just `Guide`), in outlines-core 0.2.13 and 0.2.14, with the minimal pattern `a+@[a-z.]+\.[a-z]+` on `a@b.c.dd` (the second `.` is not allowed). I have not found the cause (I suspect its match-semantics handling of overlapping greedy loops, unverified), and I did not check Outlines itself, so this is a reproducible discrepancy in the Rust core, not a confirmed bug report. Mask-set agreement with xgrammar on json_person is 68/108 and outlines-core 69/108: those differences are mostly policy (whitespace and optional-field handling in the schema translation), not checked per step here.

### Where the json_person masks differ (GPT-2, 108 steps)

`bench/diff_json_person.py` (raw: `results/diff_json_person_2026-12-06.txt`) lists, per library, the tokens only we allow and only they allow at each differing step (EOS and empty-byte tokens excluded). What the output shows:

- **outlines-core**: 39 differing steps, all inside string values, always the same: we allow the DEL byte (0x7f) as string content and it does not. Nothing it allows that we refuse on this grammar.
- **xgrammar**: 40 differing steps, inside string values. It allows raw control bytes 0x00 to 0x1f there (about 30 tokens), which strict JSON forbids, and our side allows about 22 tokens it does not, among them tokens beginning with a backslash escape (`\\`, `\"`, `\/`) and DEL. I did not investigate why it lacks the escape-start tokens here.
- **llguidance**: 71 differing steps. In 65 only we allow extra tokens: partial-key tokens (`n`, `na`, `nam` where `name` is one token), lone `{` where `{"` is one token, DEL and `\/`. This pattern suggests llguidance only offers canonical tokenizations; I have not verified that, so it is a hypothesis. In 6 steps it allows tokens we refuse; the saved output itemises them: after the last declared property it allows a comma or almost any quote-opening token (about 50,000 tokens) because the schema does not set `additionalProperties: false`, and JSON Schema's default allows extra keys. Our compiler never generates undeclared properties (objects are effectively closed), which is stricter than the schema's default but still always valid against it.

So the "mask sets equal" counts for json_person (xgrammar 68/108, llguidance 37/108, outlines-core 69/108) reflect different string and tokenization policies, not wrong masks in any one library, with the exception of the unexplained backslash-token gap, the outlines-core email discrepancy above, and xgrammar's raw control bytes (invalid per strict JSON, and our masks refuse them).

### Update 2026-12-06: threaded kernel walk (first use of the recursive schema)

The stackless walk that builds one kernel-cache entry is now split across threads by first byte (`CfgMatcher::set_threads`, default min(4, hardware threads); results are identical for every thread count, tested). Raw: `results/baselines_*_2026-12-06.csv` (this run also included outlines-core), `results/cfg_Qwen_Qwen2.5-0.5B_2026-12-06_t1.csv` and `_t4.csv`. Single runs on the 4-vCPU shared VM; the tables above are from the earlier single-threaded runs and were not rewritten.

| measure | single-threaded | 4 threads |
|---|---|---|
| Qwen2.5, JSON grammar, first-use worst mask (cold max, ms) | 102.0 | 40.0 |
| Qwen2.5, recursive schema, first use: compile + cold pass (ms) | 429 (earlier run) | 176 |
| GPT-2, recursive schema, first use (ms) | 148 (earlier run) | 117 |

For comparison, xgrammar's first use on the same recursive schema was 10.8 ms (GPT-2) and 39.3 ms (Qwen), llguidance 5.8 and 7.2 ms in the same runs. So first use is still about 11x (GPT-2) and 4.5x (Qwen) slower than xgrammar here; the gap narrowed on the large vocabulary, where there is more walk work to share across threads. The earlier single-threaded numbers came from different runs, so the speedup is indicative, not a controlled A/B except for the cold-max pair, which used the same script back to back.
