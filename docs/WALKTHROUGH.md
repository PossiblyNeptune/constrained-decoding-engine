# Walkthrough: how to explain this project

Read this before an interview. Everything here is backed by code, tests or saved outputs in this repository; where something is not
verified it says so. Do not claim novelty: Outlines, XGrammar, llguidance and llama.cpp solve the same problem. The honest
pitch is "I built it to understand the problem, measured it against them, and found where it wins and where it loses".

## 30-second version

A language model picks the next token from a vocabulary of 50k to 150k entries. To force valid output (a regex match, a JSON
schema, a recursive grammar), the engine computes, before each step, which tokens keep the output a valid prefix, sets every other
logit to minus infinity, then samples. The hard part is doing that fast: naively that is a check of every token against the grammar at
every step. The core is in C++ with Python bindings and a Hugging Face integration.

## The pipeline, in order

1. **Regex or schema to automaton.** The regex goes parser, NFA (Thompson), DFA (subset construction over byte classes), trim (every
   live state can still reach acceptance), Hopcroft minimisation. A JSON schema is first turned into a regex (`schema.py`), then the same path.
2. **Bytes, not characters.** A BPE token can end in the middle of a UTF-8 character, so the automaton steps on bytes, and the string rule is an
   explicit well-formed-UTF-8 byte grammar.
3. **Token mask from a state.** All tokens live in a trie stored as a flat preorder array: a node's subtree is the range `[i, end)`, so a
   dead branch is skipped with one jump. Walking the trie from a DFA state and advancing one byte per edge computes the mask in one pass
   instead of one pass per token. `naive_mask` (check every token) is the oracle; the fast version must equal it.
4. **Cache per state.** A DFA has few states, so each state's mask is computed once (`MaskCache`); `precompute(threads)` can build them in
   parallel. Warm cost is a lookup, then adding a precomputed 0/-inf array to the logits.
5. **Recursive grammars (Earley).** Nesting (JSON of any depth) is not regular. An Earley recogniser over bytes tracks the parse state.
   Its masks are expensive, so a "kernel cache" classifies most tokens once per kernel (the set of (production, dot) pairs without origins).
6. **Completion guarantee.** Plain masking keeps the output a valid prefix, but a model can wander until the token budget runs out. The guard
   removes tokens after which the output could no longer finish in the remaining budget (details below).
7. **Integration.** An own sampling loop (`hf.generate`) and a `LogitsProcessor` (`hf_processor.ConstrainedLogitsProcessor`) for
   `model.generate`. Not integrated into vLLM or llama.cpp.

## Ideas you must be able to explain

**Why a trie walk beats a per-token check.** Tokens share prefixes ("the", "there", "therefore"). One walk with a running automaton state
advances once per trie edge, and a state with no outgoing edge for a byte prunes the whole subtree.

**Why the kernel cache is sound (Earley).** Parsing a token from the current state needs the stack (the parents that wait for a nonterminal to finish).
The cache walks the vocabulary once with a stand-in stack in which every pending parent is marked with a sentinel origin. A token whose path never
completes anything past the current frame is decided without the stack (accept or reject). Where a completion happens past the frame (a "pop"), the
subtree is not decided: it is stored as a frontier and re-walked with the real state at mask time. A conservative flag is always safe; a missing
flag would be unsound, which is why tests assert that cached masks equal the plain walk and the Python reference.

**Why the completion guarantee is sound.**
- DFA path: `dist[s]` is the number of single-byte-token steps to reach acceptance, an upper bound on the true token distance. Keep a token iff the
  distance after it is at most the tokens left after it. The first byte of a shortest completion is always kept, so the mask never empties.
- Grammar path: the distance is the exact fewest bytes to completion over all live parses (`min_bytes_to_accept`), valid as a token bound when the
  vocabulary has a single-byte token for every byte the grammar uses (checked). The chosen token is tested and re-drawn if unsafe, which samples from the
  distribution renormalised over safe tokens.
- It is conservative: it can forbid a token that a multi-byte route could finish in time.

## Bugs the reviews found (good stories, all fixed with regression tests)

- **Kernel cache key collision:** two different parser states could share one cache entry because the key ignored whether an item began at the
  current position; the result was order-dependent wrong rejections. Fix: that bit is part of the key; test with a grammar built to trigger it.
- **Stale cache after a vocabulary was freed:** the cache was validated by pointer address, and a new vocabulary can reuse an address. Fix: a
  process-unique id per vocabulary.
- **BudgetGuard guarantee was false without single-byte tokens** in the vocabulary; fix: the guard stays active and refuses states with no single-byte route.
- **Numbers in docs that did not match their CSVs** were corrected, and benchmark claims now need a script and raw output in `results/`.

## What the measurements say (single runs, 4-vCPU shared VM, CPU only)

- Warm regex masks about 1 microsecond per step on GPT-2's vocabulary, against about 4 to 17 for xgrammar and 14 to 180 for llguidance
  (different languages and policies; not like-for-like).
- JSON grammar (Earley) warm cached masks about 0.1 ms median, with a p90 of about 1.2 ms (tokens that need the real parser state).
- Real model (Qwen2.5-0.5B, CPU): masking was 0.2 to 0.4% of step time. The forward pass dominates, so the engine matters when the model is fast (GPU) or the batch is large; I did not measure on a GPU.
- Zero-shot validity: 0 of 8 unconstrained against 8 of 8 constrained.

## Weak spots to say first

- First use of a new grammar is slow: the recursive schema took about 117 ms (GPT-2) and 176 ms (Qwen) against 11 and 39 ms for xgrammar.
  The threaded walk narrowed the large-vocabulary gap; it did not close it.
- The grammar completion guard falls back to a Python loop over all allowed tokens when most draws are unsafe (seconds per step on a 50k vocabulary with a random model; not measured with a real model).
- No GPU numbers, no vLLM or llama.cpp integration or comparison, no ThreadSanitizer run, benchmarks are single runs on a noisy machine.
- Pathological ambiguous grammars can make masks slow; Earley sets are capped (`max_set_items`), which bounds memory, not time.

## Likely questions

- *Why not just use Outlines or XGrammar?* I built it to learn the problem and compare honestly; they are the right choice in production.
- *Why is your warm path faster, and why is your first use slower?* Warm: a per-state precomputed array and no per-step work in Python's critical path in the DFA case. First use: my kernel walk visits the vocabulary trie per new kernel; xgrammar precomputes at compile time in a more optimised way.
- *How do you know masks are right?* Oracle tests against the `regex` library, `jsonschema`, `json.loads`; a naive mask as an oracle for the trie mask; Python reference versus C++ for the Earley matcher on random grammars; ASan/UBSan; two independent reviews.
- *What would you do next?* GPU measurements, a vLLM logits-processor integration, a C++ completion guard, and finding why outlines-core refuses a valid token on one regex (minimal repro in `bench/check_outlines_core_email.py`, cause unknown).
