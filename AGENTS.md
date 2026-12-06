# AGENTS.md

Guide for AI agents (and humans) working on this repository.

## What this project is

A constrained decoding engine. Given a rule (regex, JSON schema, grammar), it
computes at every decoding step which vocabulary tokens are legal, so a language
model's output is valid by construction. The research/engineering focus is
computing token masks fast: vocabulary trie, per-state mask caching, pushdown
automata for nested grammars, CPU/GPU overlap. C++17 core, Python bindings.

Owner: Anirudh Chaitanya. This is a resume/portfolio project, so honesty about
results matters more than impressive-sounding claims.

## Layout

| Path | Purpose |
|---|---|
| `cpp/include/cd`, `cpp/src` | C++ core (DFA, vocab trie, masks, regex compiler, mask cache) |
| `cpp/tests` | C++ tests (`test_core`, `test_regex`) and `bench_mask` |
| `bindings/pybind.cpp` | pybind11 module `cdengine._core` |
| `python/cdengine` | Python package: numpy helpers, JSON schema compiler, HF glue, `budget.py` (completion guarantee), `cfg.py` (recursive grammars: Python reference matcher, which is the oracle, plus `NativeMatcher` for the C++ port in `cpp/src/cfg.cpp`) |
| `tests` | pytest suite (includes oracle tests against Python `re`/`regex`) |
| `bench` | benchmark scripts; raw results go to `results/` |
| `docs` | SETUP, ARCHITECTURE, ROADMAP, BENCHMARKING, VERIFICATION |
| `scripts` | setup and sync scripts |

## Commands

Linux / WSL (the supported dev environment, see "Environment quirks"):

```bash
bash scripts/setup_linux.sh              # venv in .venv-linux, build, test, demo
source .venv-linux/bin/activate
pip install .                            # rebuild extension after C++ changes
pytest -q                                # Python tests
cmake -S . -B build -DCD_BUILD_PYTHON=OFF && cmake --build build
./build/test_core && ./build/test_regex && ./build/test_cfg  # C++ tests (test_regex includes ~5 s scaling/budget checks)
./build/bench_mask                       # micro-benchmark
```

Sanitizers: add `-DCD_SANITIZE=ON` (GCC/Clang, Linux).

## Invariants (do not break)

0. `NativeMatcher.mask(cached=True)` must equal `mask(cached=False)` which must equal the Python reference `Matcher.mask`, for ANY sequence of states served by one matcher (a review found an order-dependent cache-key bug that fixed-grammar tests missed; keep the random-grammar fuzz test passing).

1. **Everything is byte-level.** Tokens are raw byte strings, automata step on
   bytes. Never decode tokens to text inside the core; byte-level BPE tokens can
   split a UTF-8 character.
2. **`trie_mask` must equal `naive_mask`** for every automaton and vocabulary.
   `naive_mask` is the correctness oracle. Any new fast path needs a randomized
   equivalence test against it.
3. **Compiled automata are trimmed**: every live state can reach an accepting
   state. A mask must never allow a token that leads to a dead end.
4. **Empty tokens are never allowed**; EOS is allowed only in accepting states
   and is handled outside the automaton.
5. **Regex semantics are full match** over bytes. `.` matches any byte except
   `\n` (documented limitation: not UTF-8 aware).

## Honesty rules for results

- Never write a benchmark number into the README, docs, or a resume line
  unless a script in this repo produced it and the raw output is in `results/`.
- Label synthetic-vocabulary numbers as synthetic.
- Say what was and was not verified, and on which machine. Keep docs/VERIFICATION.md current.
- Report tail statistics (p90, max), not only medians: a median hid a 6x regression once.
- Include cases where this project loses to a baseline.
- Do not claim novelty over Outlines, XGrammar, llguidance, or llama.cpp
  grammars. The contribution is whatever the benchmarks show. A first comparison exists
  (bench/bench_baselines.py); it is not like-for-like (this engine is regular-grammars only).

## Environment quirks

- The owner's Windows machine blocks loading unsigned binaries it builds
  ("Application Control policy has blocked this file"), so compiled code cannot
  run natively there. The working copy lives in WSL2 Ubuntu at
  `~/constrained_decoding`. Do not try to work around the Windows policy.
- Agents with a shell on the owner's computer see the Windows folder
  `Documents\acad\constrained_decoding`, not the WSL copy. Edit there, then run
  `bash scripts/sync_from_windows.sh` inside WSL to pull changes in.
- The Windows `.venv` and WSL `.venv-linux` are separate. Never share them.
- Python is 3.14 on the owner's machines and 3.10 in the agent VM. Code must
  work on both (3.9+ syntax).
- Hugging Face model downloads may be blocked in agent sandboxes. Tests must
  not require downloading a model; model-dependent code needs a clearly marked
  optional test.

## Conventions

- C++17, `-Wall -Wextra -Wpedantic` clean. No exceptions on hot paths; parsing
  errors throw `std::invalid_argument`.
- Keep the core free of third-party dependencies (pybind11 only in bindings).
- Add or extend a test with every behavior change. Prefer property tests with
  a trusted oracle over hand-picked cases.
- Small commits with plain messages. Do not commit, push, or delete files
  unless the owner asks.
- Update `docs/ARCHITECTURE.md` when a design decision is made, with the reason.

## Working with subagents

Use subagents for independent review (fresh eyes on a component), for
adversarial test writing, and for parallel research (for example reading how
XGrammar or llguidance structures its mask cache). Give each a self-contained
brief; they do not see this conversation. Do the main implementation inline.
