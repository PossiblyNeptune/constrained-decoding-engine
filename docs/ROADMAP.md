# Roadmap (about 8-10 weeks, one person)

Each stage ends with something runnable and a recorded number. Cut from the
bottom if time runs short.

| Stage | Weeks | Deliverable | Status |
|---|---|---|---|
| 0 Scaffold | - | DFA, trie, masks, bindings, tests | done |
| 1 Real model loop | 1 | Own sampling loop around a small HF model; unconstrained baseline tokens/sec | done; measured with Qwen2.5-0.5B on CPU in the VM (8 tokens/s, masking under 1% of time); GPU numbers still to run on your hardware |
| 2 Regex to DFA | 1-2 | Regex compiler, real tokenizer vocab as bytes | done: tested against the `regex` library (membership and prefix viability), real GPT-2 vocab checked against an oracle |
| 3 JSON schema | 1-2 | Schema to regex for objects, arrays, enums, strings, numbers | done (supported subset documented); property-tested end to end with `jsonschema` |
| 4 Grammar + stack | 2 | Pushdown automaton for nested grammars (recursive JSON, a SQL subset); runtime check for stack-dependent tokens | Earley matcher done in Python (oracle) and C++ (plain walk median 1.33 ms / p90 34 ms per JSON mask on GPT-2, kernel-cached warm median 0.094 ms / p90 1.2 ms); wired into `generate(grammar=...)`, kernel mask cache, `compile_schema_grammar` for recursive schemas |
| 5 Mask caching and speed | 1 | Per-state cache (done); flat trie (done); next: smarter first-visit cost, byte-class compression | partly done; see BENCHMARKING.md |
| 6 Benchmarks | 1 | Compare against Outlines, XGrammar, llguidance, llama.cpp grammars on identical grammars | first pass done against xgrammar, llguidance and outlines-core (regex, one schema, one recursive schema where supported; GPT-2 and Qwen); llama.cpp not done (blocked); first use of a new grammar is the weak spot |
| 7 Overlap (optional) | 1 | Compute next mask on CPU during GPU forward pass | not started |
| 8 Puzzle layer (optional) | 1 | Sudoku / logic-grid constraints verified with a solver | not started |

### Next concrete steps

1. Run `bench/bench_generate.py --model <a real ~0.5B-1B model>` on your machine (ideally GPU) to see the mask share where the forward pass is fast.
2. Extend stage 6: more grammars and tokenizers (done for Qwen2.5, 151k tokens; SentencePiece/Llama-2 style: bytes and masks verified, not benchmarked), longer workloads, llama.cpp (Outlines: outlines-core done, see BENCHMARKING.md), on your hardware.
3. ~~Completion guarantee under a token budget~~ done (BudgetGuard, `generate(..., guarantee_completion=True)`; conservative, see ARCHITECTURE.md).
4. Cut first-use cost (worse on larger vocabularies: recursive schema first use is 176 ms under Qwen with the threaded kernel walk, was 429 ms, vs 39 ms for xgrammar): free-text string states cost about 1.1 ms per first visit on the recursive path (and 90 to 160 us on the DFA path); done for the DFA path: `MaskCache.precompute(threads)` (about 3x with 4 threads on json_person); open for the Earley path. Completion guarantee for grammars: done in Python (`GrammarBudgetGuard`, `generate(grammar=..., guarantee_completion=True)`); open: a C++ port to make the exhaustive fallback fast.

## First week, day by day

1. Install toolchain, run `setup_windows.ps1`, get tests green on your machine.
2. Read the XGrammar and llguidance papers/docs; write 10 lines in
   docs/ARCHITECTURE.md on where your design differs.
3. Load a small model with `transformers`; write the sampling loop; confirm it
   generates text with greedy decoding.
4. Add tokens/sec timing around the loop; record the unconstrained baseline.
5. Export the real tokenizer vocabulary as bytes; feed it to `VocabTrie`; time
   `trie_mask` on a real vocab (expect different numbers than the synthetic ones).
6. Hand-build a DFA for one regex; constrain real generation; eyeball outputs.
7. Commit, write down what surprised you.

## Cut list (in order)

Puzzle layer, CPU/GPU overlap, SQL grammar, comparison against more than two
baselines.
