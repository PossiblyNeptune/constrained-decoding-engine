# Constrained Decoding Engine

A C++ engine that makes a language model's output always follow a rule (regex or JSON
schema). At each decoding step it computes which vocabulary tokens are legal given the output
so far, masks the rest of the logits to `-inf`, then samples. Output is valid by construction.

The project is about the hard part: computing those masks **fast**, and being honest about what
the measurements show.

## Status

| Area | State |
|---|---|
| Regex compiler (C++): parser, NFA, subset construction, trim, Hopcroft minimization | done, tested against the `regex` library |
| JSON schema compiler (supported subset) | done, property-tested end to end with `jsonschema` |
| Token masks: naive oracle, flat-trie fast path, per-state cache | done |
| Hugging Face loop with KV cache, real tokenizer vocab as bytes | done, tested on a tiny model |
| Completion guarantee under a token budget | done (`guarantee_completion=True`, conservative; also for grammars, Python reference guard) |
| Recursive JSON schemas | `compile_schema_grammar` (cyclic `$ref` via marker bytes stitched into a grammar), tested with jsonschema; not benchmarked |
| Recursive grammars | Earley matcher: Python reference (`cdengine.cfg`, about 89 ms median per mask on GPT-2) and a C++ port (`NativeMatcher`): same masks on every tested position, plain walk median 1.331 ms / p90 33.877 ms, with the kernel cache (default) warm median 0.094 ms / p90 1.204 ms per JSON mask on GPT-2 (two documents, noisy shared VM); on Qwen2.5 (151k tokens) warm median 0.197 ms / p90 1.172 ms; usable via `generate(..., grammar=...)` |
| Parallel mask precompute (`MaskCache.precompute`) | done, DFA path; about 3x on 4 threads for json_person (about 37 ms to 12.5 ms) |
| Comparison against other libraries | first pass vs xgrammar, llguidance and outlines-core (the Rust engine under Outlines; regex and one schema; no recursive support there) on GPT-2, single runs; llama.cpp not yet. Mask differences analysed in docs/BENCHMARKING.md |

Verified: 271 Python tests pass; the three C++ test programs pass separately and are clean under AddressSanitizer and
UBSan (raw output: `results/sanitizer_cpp_tests_2026-12-05.txt`, rerun with the threaded kernel walk in `results/sanitizer_cpp_tests_2026-12-06.txt`); two independent reviews found and led to fixes for several bugs (see
`docs/VERIFICATION.md`). Everything was verified in a Linux VM and then on your WSL install for the
original scaffold; later changes are verified only in the VM until you run them.

## Quick start (WSL / Linux)

```bash
bash scripts/setup_linux.sh               # venv, build, tests, demo
source .venv-linux/bin/activate
python examples/toy_demo.py               # no ML dependencies
bash scripts/setup_linux.sh --with-llm    # adds CPU torch + transformers
python examples/hf_demo.py --schema examples/person.schema.json --prompt "Person:" --temperature 1.0
```

Windows blocks the compiled extension on some machines; use WSL (docs/SETUP.md).

```python
import cdengine as cd
dfa = cd.compile_schema({"type": "object",
                         "properties": {"city": {"type": "string", "maxLength": 8},
                                        "pop": {"enum": [1000, 20000]}},
                         "required": ["city", "pop"]})
# then cdengine.hf.generate(model, tokenizer, prompt, dfa) constrains a real model
```

## Use inside `transformers` (`model.generate`)

```python
from transformers import LogitsProcessorList
from cdengine.hf_processor import ConstrainedLogitsProcessor
proc = ConstrainedLogitsProcessor(tok, dfa=cd.compile_schema(schema), vocab_size=model.config.vocab_size)
out = model.generate(**inputs, logits_processor=LogitsProcessorList([proc]), max_new_tokens=64)
```

Greedy and sampling, any batch size, DFA or grammar (`grammar=Grammar(...)`); beam search is detected and refused. Tested with the tiny
model (batch of 2 on a schema, a JSON grammar run, the beam-search error). Not integrated with vLLM or llama.cpp.

## Example (real model, Qwen2.5-0.5B base, greedy, CPU)

```
$ python examples/hf_demo.py --model Qwen/Qwen2.5-0.5B --schema examples/person.schema.json --unconstrained ...
constrained  : {"name":"Ana","age":31,"hobbies":["chess","hiking"]}        # stops cleanly, schema-valid by construction
unconstrained:  {"name":"Ana","age":31,"hobbies":["chess","hiking"]}\nText: John is 28 and enjoys painting ...   # keeps rambling

$ python examples/hf_demo.py ... --schema examples/tree.schema.json --recursive     # recursive $ref, any nesting depth
constrained  : {"label":"src","children":[{"label":"app","children":[]},{"label":"lib","children":[{"label":"utils",...
```

(Raw outputs: `results/demo_person_2026-12-05.txt`, `results/demo_tree_2026-12-05.txt`.)

Does the constraint matter? `bench/bench_validity.py`, 8 sampled seeds at temperature 1.0, same model: with a one-shot example in the
prompt the unconstrained model was already schema-valid 8/8 times (constrained 8/8); with a zero-shot prompt **0/8 unconstrained vs 8/8
constrained** (the model answered with Python lists, wrong keys, or explanations). Validity only; the constrained text is valid, not
necessarily sensible (for example an odd hobby string). Small sample, details in docs/BENCHMARKING.md.

## Layout

| Path | Purpose |
|---|---|
| `cpp/include/cd`, `cpp/src` | C++ core: DFA, regex compiler, vocab trie, masks, mask cache |
| `bindings/pybind.cpp` | Python extension `cdengine._core` |
| `python/cdengine` | schema compiler (regex and recursive-grammar targets), tokenizer vocab, HF glue, `cfg.py` (recursive grammars, Python reference + native wrapper), `budget.py` (completion guarantee), numpy and fuzz helpers |
| `tests`, `cpp/tests` | pytest suite (oracle and property tests) and C++ tests |
| `bench` | benchmark scripts; raw results in `results/` |
| `docs` | SETUP, ARCHITECTURE, ROADMAP, BENCHMARKING, VERIFICATION |
| `AGENTS.md` | guide for AI agents and humans working in the repo |

## Measured so far (details and caveats: docs/BENCHMARKING.md)

On GPT-2's real 50k-token vocabulary, on a shared VM, single run:

- A cached mask costs about 0.8 us. Computing one with the flat trie took about 3 us (heavily pruned
  states) up to about 0.9 ms (worst state seen); the naive scan took about 250 us to 1.1 ms.
- The flat-trie mask is about 4x faster than the naive scan on a loose grammar and fixed a case
  where the first (pointer) trie was slower than naive.
- Constrained generation with a tiny random model runs at about 85 to 95 percent of unconstrained
  speed (that measures the loop overhead only). With Qwen2.5-0.5B on a CPU, masking took 0.3 to 0.5 ms per token,
  0.2 to 0.4 percent of generation time (about 8 tokens/s either way); on a GPU the share would be larger.

Against xgrammar 0.2.9 and llguidance 1.9.1 (first pass): the allowed-token sets match on every regex step
tested, warm per-token mask time is lower here but not like-for-like (masks are cached per state and the others run a parser),
and first use of a new JSON schema is **slower** than both, by about 11x versus xgrammar on a recursive schema with free-text
strings (117 ms vs 11 ms on GPT-2 with the threaded walk, 148 ms single-threaded). Details and limits: docs/BENCHMARKING.md.

## Known limitations

For an interview-oriented explanation of the design, the bugs found and the weak spots, read `docs/WALKTHROUGH.md`. See `docs/ARCHITECTURE.md`. The important ones: completion under a token budget is guaranteed only
with `guarantee_completion=True` (otherwise an unbounded `[0-9]+` can be cut off as a valid prefix), recursive grammars only through the slower Earley path (its completion guarantee runs in Python and can be slow near the end of a budget), and unsupported
JSON-schema keywords raise instead of being ignored.
