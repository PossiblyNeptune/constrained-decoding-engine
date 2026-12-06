# Verification log

What was checked, how, and where. Update this when it changes.

## Automated tests (261 at last run (Python tests only; the C++ programs run separately, see below), Linux VM, GCC 11, Python 3.10)

- `cpp/tests/test_core.cpp`, `test_regex.cpp`: hand cases, randomized trie-vs-naive equivalence,
  minimization, trimming, out-of-range states, cache bounds, scaling and budget limits.
- `tests/test_regex.py`: 60 random patterns (including lazy quantifiers) against the `regex`
  library for membership and prefix viability; mask equality against brute force; minimality
  against a slow reference minimizer; error handling.
- `tests/test_schema.py`: about 300 random accepted strings per schema, validated by `json` and
  `jsonschema`, with and without flexible whitespace; unsupported and invalid schemas raise.
- `tests/test_vocab_hf.py`: real GPT-2 tokenizer (bytes round trip, full-vocabulary mask versus
  oracle) and a tiny model (constrained outputs always match). Skipped without network or torch.
- `tests/test_vs_baselines.py`: allowed-token sets on regex grammars equal those of xgrammar and
  llguidance at every step (needs those libraries; skipped otherwise).
- `tests/test_vocab_hf.py` completion-guarantee tests: unbounded pattern finishes within budgets 4 to 12 for every seed at
  temperature 0 and 1.5; too-small budget raises; the guard distances are achievable via single-byte tokens.
  Spot check on tiny-gpt2 (budget 5, temp 1.5, 40 seeds, `-?[0-9]+\.[0-9]{2}`): 1/40 complete without the guard, 40/40 with it
  (ad hoc run, not saved in results/).
- `tests/test_cfg.py` (recursive grammars): balanced parentheses exact against a Python oracle (acceptance and viable
  prefix), token masks against brute force, 300-deep nesting, nullable and left-recursive rules, grammar errors, and the JSON
  grammar against `json.loads` on 400 valid documents plus about 1200 single-byte mutations (agreement on all, over 100 rejections),
  plus mask-vs-brute-force and no-dead-end checks on random walks. Not checked: UTF-8 validity inside strings (the grammar is byte-level,
  so any byte of 0x80 or above is accepted in a string), and large grammars.
- `tests/test_cfg_native.py`: the C++ Earley matcher agrees with the Python reference on feed result, acceptance and token masks
  (mutated JSON documents, four small grammars on random strings), failed feeds leave state unchanged, 3000-deep nesting, bad
  input rejected. `cpp/tests/test_cfg.cpp` (balanced parentheses vs an exact oracle, masks, deep nesting) was run under ASan/UBSan, clean.
  The Python extension itself was not run under sanitizers. `bench/bench_cfg.py` asserts native and reference masks are equal at every
  one of the 74 positions of its document.
- `generate(grammar=...)` with tiny-gpt2: balanced-bracket grammar and the JSON grammar always yield viable prefixes (checked with the
  reference matcher); runs that end accepting are balanced / parse with `json.loads`. Combining `grammar` with `dfa` raises.
- `tests/test_schema_grammar.py` (recursive schemas): a recursive tree schema and an expression-tree schema: 150 valid instances
  each accepted; about 450 single-byte mutations per schema, with every accepted mutation valid under `jsonschema` (accepted implies valid;
  the reverse is not claimed, because the grammar fixes key order and whitespace); 120-deep nesting; Python and C++ matchers agree byte by byte;
  random masked walks that reach acceptance validate. Not checked: schemas combining recursion with many other keywords, performance.
- `mask_cached` equals the plain walk at every position for the JSON grammar, balanced parentheses and a recursive schema grammar, plus
  random masked walks (tests/test_cfg_native.py) and every position of the benchmark document (bench/bench_cfg.py asserts it).
  `generate` reuses one matcher's cache across calls (hits grow, no new entries).
- `MaskCache::precompute` equals lazily computed masks for 1, 3 and 8 threads (C++ and Python tests); the C++ suite including it is clean under
  ASan/UBSan. ThreadSanitizer could not be run (the VM kernel refuses its memory mapping), so data-race freedom is argued, not tested: threads write
  distinct slots of a pre-sized vector and share only read-only inputs.
- Second tokenizer (Qwen2.5-0.5B, 151,665 tokens): bytes round-trip; full-vocabulary masks equal the `regex` oracle on five prefixes; allowed-token sets
  equal xgrammar's and llguidance's on the regex grammars (tests/test_vs_baselines.py, now parametrized over GPT-2 and Qwen). 
- SentencePiece/Llama vocabulary (TinyLlama, 32,000 tokens, byte-fallback `<0xNN>` tokens, `▁` as space): token bytes reconstruct text exactly (apart from the
  tokenizer's own dummy leading space), full-vocabulary masks equal the `regex` oracle on five prefixes. Not checked: running xgrammar/llguidance on it, generation with a Llama-family model.
- Special-token policy: this engine never allows empty-byte (special) tokens; xgrammar allows some inside JSON strings. The baseline comparison and test exclude them, and 31 of 32 differing steps under Qwen were exactly this.
- `bench/bench_validity.py`: validity counts checked by `jsonschema` on saved outputs (`results/validity_*.jsonl`); constrained outputs were valid in all 16 samples, as guaranteed. Small sample.
- C++ tests also run clean under AddressSanitizer and UBSan.

## Independent review

A separate reviewer agent, with no view of the implementation work, fuzzed the regex compiler
and schema layer. Bugs it confirmed, and what was done:

| Finding | Fix |
|---|---|
| Lazy quantifiers (`a+?`) wrongly accepted the empty string | `?` after a quantifier is consumed; regression tests |
| `const`/`enum` not checked against `type`; overlapping `oneOf` silently loosened; empty `anyOf`/`type` lists, NaN/Infinity, lone surrogates, bad bounds accepted | all now raise; `oneOf` allowed only when branches are provably disjoint |
| Minimization was quadratic (16 s for a 10k-state chain) | Hopcroft; 0.06 s; minimality tested against a reference |
| Out-of-range or empty automaton states segfaulted | bounds checks in `Dfa::step/accepting`; tests |
| `MaskCache` could index past its size if the automaton grew | size checked at construction; test |
| Pathological patterns used up to 850 MB | budgets on DFA cells and set elements (now about 310 MB peak, rejected cleanly) |

Reviewer findings left as documented behavior: `\xHH` is a raw byte; `a{,}` is a literal;
the schema compiler supports a narrower subset than JSON Schema (it never loosens silently).

### Second review (recursive grammars, kernel cache, budget guard, claims audit)

A fresh reviewer agent attacked the newer code and audited the docs against `results/`. Confirmed problems and what was done:

| Finding | Fix |
|---|---|
| **`mask_cached` unsound**: the cache key ignored which items began at the current position, so two different states could share one entry and the second lost valid tokens (order dependent; reproduced with a 7-rule grammar). My earlier equality tests passed only because their grammars never collided. | Key now includes a began-at-this-position bit per item; regression test with the reviewer's grammar in both orders; new fuzz test that drives one cached matcher through random prefixes of 150 random grammars against the plain walk and the Python reference |
| Kernel cache compared `VocabTrie` pointers, so a new trie at a reused address got stale masks (50/50 trials wrong) | `VocabTrie::uid()` (process-unique id) is the cache key; regression test |
| `BudgetGuard` guarantee false when the vocabulary lacks single-byte tokens needed by the grammar (`DeadEnd` although `max_new_tokens >= min_budget()`) | guard active from the first step whenever a state has no single-byte route and never offers tokens into such states; regression test; caveat documented |
| Whitespace regex could use a marker byte in `compile_schema_grammar` and silently break rules | rejected with `ValueError`; test |
| Root-recursive `{"$ref": "#"}` unsupported | supported; test |
| Literal over 65535 bytes raised a bare `ValueError` from C++ | now `GrammarError`; test |
| `assert` used for internal checks in `generate` (stripped by `python -O`); vocabulary narrower than logits crashed | explicit exceptions; padding |
| Docs: stale or wrong numbers (recursive benchmark text did not match its CSV, ROADMAP/README stale), stale "no recursive grammars", "10 to 14x", "~15x np.where", unbacked synthetic and demo numbers, ASan claims without output | benchmark rerun with a fixed script (new CSVs, documents text now generated from them), raw outputs saved (`results/bench_mask_synthetic_*`, `apply_mask_*`, `demo_*`, `sanitizer_cpp_tests_*`), stale statements rewritten, old CSV moved to `results/superseded/` |

Left open from that review: pathological ambiguous grammars can make masks very slow and there is no size or time guard; an exception inside a `precompute` worker thread would
terminate the process; TSan not run; the kernel cache is cleared wholesale at 4096 entries; some earlier statements about xgrammar/llguidance details (`-0`, special tokens, DEL and `\/`)
come from ad hoc investigation scripts without saved output (the special-token count is reproducible with `bench/bench_baselines.py` plus the policy exclusion).

## Not verified

- Anything on your Windows host (blocked by an application-control policy there).
- Behavior with a real, non-trivial model, large vocabularies (about 150k tokens), or grammars with
  hundreds of thousands of states.
- Performance on your hardware: all numbers come from a shared 4-vCPU VM.
- Comparison with Outlines and llama.cpp; larger vocabularies; longer workloads (a first comparison with
  xgrammar and llguidance exists, with its limits stated in docs/BENCHMARKING.md).

## Hardening: Earley set limit and precompute exceptions (2026-12-06)
- `CfgMatcher`/`NativeMatcher(max_set_items=1_000_000)`: an Earley set larger than the limit throws instead of exhausting memory/time. Test: `test_pathological_ambiguity_is_bounded`.
- `MaskCache::precompute`: worker exceptions are captured and rethrown on the caller thread (previously would `std::terminate`). The failure path itself is not exercised by a test (no way to inject a fault yet); only the normal path is tested.
- Full suite: 263 passed.
- 2026-12-06: the GPT-2 recursive-matcher CSV (then dated 2026-12-05, now in results/superseded/) was regenerated (a no-reference run overwrote it by mistake, then a full run restored it); the GPT-2 column in BENCHMARKING.md now matches that CSV. Lesson: bench_cfg.py --no-reference overwrites the same file; do not use it for the GPT-2 run.
- 2026-12-06: step_into reuses a thread_local seeds vector (one allocation less per trie node). Effect on Qwen first use: cold max 63.7 -> 59.3 ms, plain median 1.95 -> 1.89 ms; about 5%, within this VM's run-to-run noise, so no speedup is claimed. Qwen column of BENCHMARKING.md synced to the re-run CSV.
- 2026-12-06: added outlines-core to bench_baselines.py (regex + json_person; recursive skipped). Unconfirmed discrepancy: outlines-core refuses a valid '.' on the email regex (bench/check_outlines_core_email.py); not diagnosed. json_person mask-set differences vs ours for all three libraries were not individually explained.
- 2026-12-06: outlines-core discrepancy narrowed to a minimal pattern (a+@[a-z.]+\.[a-z]+ on a@b.c.dd); reproduces with Index alone, in 0.2.13 and 0.2.14. Cause unknown.
- 2026-12-06: bench/diff_json_person.py classifies json_person mask differences vs xgrammar/llguidance/outlines-core (DEL, control bytes, escape-start tokens, canonical tokenization hypothesis for llguidance). The 6 llguidance steps where it allows tokens we refuse are not itemised; xgrammar's missing backslash tokens unexplained.
- 2026-12-06: the 6 llguidance steps where it allows more than we do are additionalProperties (JSON Schema default true; our compiler emits only declared keys, so we are stricter yet valid). xgrammar's missing backslash-start tokens still unexplained; our side is covered by the oracle tests vs jsonschema.
- 2026-12-06: additionalProperties behaviour documented in schema.py docstring and pinned by test_additional_properties_is_accepted_but_never_generated. Full suite: 264 passed.
- 2026-12-06: llama.cpp baseline started (libllama built from the llama-cpp-python 0.3.38 sdist under /tmp, not part of the project) but stopped: running the vendored convert_hf_to_gguf.py to make a vocab-only GGUF was denied by the auto-mode permission classifier. Not worked around. No llama.cpp numbers exist.
- 2026-12-06: first step toward a completion guarantee for grammars: `Grammar.nt_min` (shortest string per nonterminal) and `Matcher.min_bytes_to_accept()` (Python reference only, exact shortest completion over all live parses: rest of each item plus the cheapest way to finish its parents, relaxed to a fixpoint for left-recursive cycles). `test_min_bytes_to_accept_matches_brute_force` compares it with a BFS over bytes a/b on random grammars (more than 200 prefixes; prefixes needing more than 9 bytes are skipped). Spot checks on JSON: '{' 1, '{"a"' 3, '[[[' 3. NOT done: C++ port, using it as a token filter (needs the distance after each candidate token; only worth evaluating near the end of the budget), and generate() integration. Full suite: 265 passed.
- 2026-12-06: `GrammarBudgetGuard` + `generate(grammar=..., guarantee_completion=True)`. Soundness argument: token distance <= byte distance (min_bytes_to_accept) when the vocabulary has a single-byte token for every byte the grammar's classes can use (checked; else ValueError); a token is safe iff min bytes after it <= tokens left after it; the first byte of a shortest completion is always safe, so the safe set is never empty when min_budget <= max_new_tokens. generate() samples, checks the chosen token and re-draws (rejection sampling = distribution renormalised over safe tokens); after 64 rejections it filters all allowed tokens. Tests: `test_grammar_guard_random_policy_always_finishes_in_budget` (no model, 150 runs, budgets 1 to 14, JSON grammar, tiny mixed vocab: always accepting within budget, safe set never empty), greedy run with the tiny model for budgets 1/4/12, budget-too-small and missing-single-byte errors. Measured limitation: with the random tiny model sampled at temperature 0.7 to 1.5, seed 1 hit the exhaustive fallback and a step took 18 s (or exceeded 20 s); real models concentrate probability, but I did not measure that. Found while testing: JSON_GRAMMAR accepts invalid UTF-8 byte sequences inside strings (byte-level), now listed in ARCHITECTURE known gaps. Full suite: 268 passed.
- 2026-12-06: JSON_GRAMMAR strings now enforce well-formed UTF-8 (same ranges as the schema compiler; escapes unchanged); test_json_grammar_strings_are_valid_utf8 on Python and native matchers. Recursive-matcher benchmarks re-run with the new grammar (results/cfg_*_2026-12-06.csv; the 12-05 files moved to results/superseded/): the JSON string state is more complex, so plain-walk p90/max grew (GPT-2 18 to 34 ms, Qwen 55 to 100 ms), medians and warm cached masks barely moved, Python reference p90 doubled. Full suite 269 passed.
- 2026-12-06: cdengine.hf_processor.ConstrainedLogitsProcessor (transformers LogitsProcessor, per-row state, DFA or grammar, beam search refused). Test: test_logits_processor_with_model_generate (batch 2 greedy and sampled on a schema validated with jsonschema; grammar run viable prefix; beam error). Only the tiny model was tried; no GPU, no vLLM.
- 2026-12-06: threaded kernel walk (Scratch per thread, ranges by first byte, partial results merged, exceptions rethrown on the caller). test_parallel_kernel_walk_gives_identical_entries (30k-token vocab, thread counts 1 and 4, masks and cache stats equal). Benchmarks in BENCHMARKING.md 'Update 2026-12-06'; results/cfg_Qwen_..._t1/_t4.csv. Not run: TSan (unusable in this VM), so thread safety rests on the design (no shared mutable state during the walk) and the equality test.
- 2026-12-06: C++ test threaded_walk (40,000-token vocabulary, trie asserted to have >= 20,000 nodes so the threaded path really runs; 1 vs 4 threads equal; cached == plain) added to test_cfg; the first version silently stayed single-threaded (caught by the node-count CHECK). test_core and test_cfg clean under ASan/UBSan: results/sanitizer_cpp_tests_2026-12-06.txt. ASan/UBSan do not detect data races; TSan still not runnable here.
- 2026-12-06: llama.cpp baseline retried once after the user said to unblock whatever; the permission classifier denied running the vendored convert_hf_to_gguf.py again. Not worked around. To do it yourself: build llama.cpp, run its convert_hf_to_gguf.py with --vocab-only on the GPT-2 tokenizer files, then time llama_sampler_init_grammar masks on the same workloads. No llama.cpp numbers exist.
