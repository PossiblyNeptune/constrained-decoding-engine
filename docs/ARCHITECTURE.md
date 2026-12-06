# Architecture

## Data flow per decoding step

```
model forward pass  -->  logits[vocab]
                              |
state --> mask(state) --> apply (-inf where bit = 0) --> sample --> token
  ^                                                                   |
  +------------------ advance DFA through token bytes <---------------+
```

## Components

**Dfa** (`cd/dfa.hpp`): byte-level automaton, dense 256-wide transition rows.

**Regex compiler** (`cd/regex.hpp`, `src/regex.cpp`): parser -> AST -> Thompson NFA
-> subset construction over byte equivalence classes -> trim -> Hopcroft minimization.
Semantics and limits are documented in the header (full match; ASCII `\d\w\s`; `.` is
any byte except `\n`; no anchors, backreferences or lookaround).

**VocabTrie** (`cd/vocab_trie.hpp`): all tokens as raw byte strings in a trie, also
stored in a flat depth-first (preorder) array where a node's subtree is the range
`[i, end)`. A dead branch is skipped with one jump.

**Mask builders** (`cd/mask.hpp`): `naive_mask` is the correctness oracle;
`trie_mask` scans the flat trie; `trie_mask_tree` is the earlier pointer-based walk, kept
only so benchmarks can compare layouts. All return packed `uint64` bitsets and must agree.

**MaskCache** (`cd/mask_cache.hpp`): computes each state's mask once on first use.

**JSON schema compiler** (`python/cdengine/schema.py`): schema -> regex -> DFA.

**Vocabulary** (`python/cdengine/vocab.py`): tokenizer -> raw bytes per token id
(byte-level BPE and SentencePiece-style), special tokens map to `b""`.

**HF glue** (`python/cdengine/hf.py`): own sampling loop with KV cache around a
Hugging Face causal LM; applies the mask, tracks the automaton state, reports timings.

## Decisions and why

- **Bytes, not text.** Byte-level BPE tokens can split a UTF-8 character, so the
  automaton steps on bytes. JSON string characters are therefore an explicit valid-UTF-8
  byte grammar, not `[^"]`; otherwise a model could emit invalid UTF-8.
- **Trimmed automata.** Every live state can reach acceptance. Without trimming, a mask
  could allow a token that leads to a dead end and the output would be a valid prefix that
  can never complete.
- **Surrogate escapes excluded** from JSON strings (`\uD800`-`\uDFFF`), so one escape is
  always one code point and `minLength`/`maxLength` are exact.
- **Object properties are emitted in schema order**; optional properties may be skipped.
  Extra keys are never generated. Optional-property handling is quadratic in the number
  of optional properties (capped at 16).
- **EOS lives outside the automaton**: allowed only in accepting states. Empty tokens
  (including special tokens) are never allowed.
- **Flat trie over pointer trie.** Measured (see docs/BENCHMARKING.md): the pointer-style
  tree was about 13x slower than the flat scan on the two loose synthetic grammars (20317 vs 1560 us, 21489 vs 1635 us) and
  slower than the naive scan there; on the tight grammar `[0-9]+` it was about 1.9x slower (64 vs 34 us). Raw output: results/bench_mask_synthetic_2026-12-05.txt.
- **Dense 256-wide DFA rows** cost 1 KiB per state. Fine for these grammars; revisit with
  byte-class compression if state counts reach the hundreds of thousands.

## Known limitations

- **Completion under a token budget is guaranteed only with `guarantee_completion=True`** (DFA path;
  see "Completion guarantee" below). Without it, if `max_new_tokens` runs out first (an unbounded `[0-9]+`
  with a model that keeps emitting digits), the output is a valid prefix but not a full match. There is no
  completion guarantee for the Earley (recursive grammar) path.
- **Recursive grammars run on a slower, separate engine** (Earley matcher with a kernel cache, see below),
  not on a pushdown automaton.
- **Unsupported JSON-schema keywords raise** instead of being ignored: numeric bounds,
  `pattern`, `format`, arrays without `items`, unconstrained values.
- **`.` and negated classes are byte-level**, not UTF-8 aware; non-ASCII characters are
  rejected inside `[...]` classes.

## Completion guarantee under a token budget (BudgetGuard)

Decision: guarantee completion with a conservative single-byte-token distance, not an exact token distance.
Reason: the exact minimum token count needs a search over the vocabulary for every state; the single-byte
bound is a cheap reverse BFS and is a sound upper bound (multi-byte tokens can only be faster).
Cost: it can forbid a token whose multi-byte route would still have finished in time, and it needs the
vocabulary to contain the single-byte tokens the grammar uses (true for byte-level BPE such as GPT-2; a
SentencePiece vocabulary without byte fallback may give distance -1 for some states).
It filters in a Python loop over allowed tokens, but only in the last `max_dist` steps of the budget.
Caveat found in review and fixed: if some automaton state has no single-byte route to acceptance (a vocabulary missing bytes the grammar needs), the guard now stays active
from the first step and never offers a token leading into such a state; before, it activated too late and `generate` could hit an empty mask although
`max_new_tokens >= min_budget()`. `min_budget()` is -1 (and `generate` raises) if the start state itself has no such route. Byte-level BPE vocabularies with all 256 byte tokens
(GPT-2, Qwen) are unaffected. There is no such guarantee on the grammar (Earley) path.

## Recursive grammars: reference Earley matcher (`cdengine.cfg`)

Decision: first build a correct, simple recognizer (Earley with the Aycock-Horspool nullable fix, unproductive
rules pruned so a non-empty item set means a viable prefix), and defer the fast C++ pushdown automaton.
Reason: an oracle-tested reference is what a faster implementation will be checked against, as `naive_mask` is for the trie.
Cost of the Python reference, measured (`bench/bench_cfg.py`, `results/cfg_openai-community_gpt2_2026-12-06.csv`): about 90 ms median and 0.6 s p90 per token mask on the
50k GPT-2 vocabulary with the JSON grammar (earlier runs 45 to 93 ms on this noisy VM), because each mask walks the vocabulary trie in Python. That is why the C++ port exists;
the reference stays as the oracle, and `generate(grammar=...)` uses the C++ matcher.
Update: the C++ port (`cpp/src/cfg.cpp`, `NativeMatcher`) keeps the algorithm and adds a hash set per Earley set, a sorted index of
items waiting on each nonterminal (so completion does not scan the origin set), a 256-bit set of scannable bytes per set (so dead trie branches are
rejected in O(1)), and a preorder walk of the flat trie. It is checked against the Python reference, which stays the oracle.
Recursive JSON schemas (`compile_schema_grammar`): the schema is lowered to regexes as before, except a `$ref` that is already being
expanded becomes a marker byte (control bytes 0x01..0x1f minus tab, LF, CR, at most 28 distinct targets; JSON text cannot contain them).
Each regex becomes a DFA and the DFAs are stitched into one grammar (DFA state = nonterminal, a marker edge = a nested instance of that rule).
Reason: this reuses all the schema semantics and its tests instead of writing a second schema compiler. Cost: right-linear grammars make
an Earley completion cost proportional to the length of the rule instance being closed.
Mask cache for the Earley matcher: see BENCHMARKING.md. Design reason: xgrammar-style "context-independent tokens are precomputed per state" needs a
state; an Earley set has none, so the state is the kernel of (production, dot) pairs and a "pop" is any completion of an item that began before the current
position. A conservative flag is safe (the token is simply re-checked with the real state); a missing flag would be unsound, which is why equality with the plain walk
is asserted in tests and in the benchmark. The grammar syntax gained `/regex/` atoms for the same reason: regular sub-languages (strings, numbers, whitespace) become
inlined DFAs, which do not trigger completions inside a token.
Known gaps: user grammars are byte-level (no UTF-8 validation of `[^"]`-style classes; JSON_GRAMMAR and the schema compiler do enforce UTF-8 in strings), completion guarantee for grammars exists (`GrammarBudgetGuard`, Python reference matcher, exact byte distance, checks the chosen token and re-draws; when most draws are unsafe it falls back to filtering every allowed token in Python, which takes seconds per step on a 50k vocabulary; needs a single-byte token for every byte the grammar can use), first use of a new grammar is slow on large
vocabularies (about 60 ms per free-text string kernel on a 151k vocabulary), pathological ambiguous grammars can make masks very slow (Earley sets are capped at `max_set_items`, default 1,000,000, which bounds memory but not necessarily time),
and `generate(grammar=...)` requires the vocabulary width to match the logits.
