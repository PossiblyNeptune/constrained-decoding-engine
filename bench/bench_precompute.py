"""Time to compute every state's token mask (full vocabulary) with 1, 2, 4 threads.
Writes results/precompute_gpt2_<date>.csv. Masks are asserted equal across thread counts."""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment, write_csv  # noqa: E402

import cdengine as cd  # noqa: E402
from cdengine.vocab import Vocab  # noqa: E402
from bench_baselines import PERSON  # noqa: E402

GRAMMARS = {"json_person": lambda: cd.compile_schema(PERSON),
            "email": lambda: cd.compile_regex(r"[a-z0-9._]+@[a-z0-9.]+\.[a-z]{2,}")}

if __name__ == "__main__":
    from transformers import AutoTokenizer
    vocab = Vocab.from_tokenizer(AutoTokenizer.from_pretrained("openai-community/gpt2"))
    env = environment()
    rows = []
    for name, make in GRAMMARS.items():
        dfa = make()
        ref = None
        for threads in (1, 2, 4):
            times = []
            for _ in range(5):
                cache = cd.MaskCache(dfa, vocab.trie)
                t0 = time.perf_counter()
                cache.precompute(threads)
                times.append((time.perf_counter() - t0) * 1e3)
            masks = [bytes(cache.get(s)) for s in range(dfa.num_states())]
            ref = ref or masks
            assert masks == ref                      # identical whatever the thread count
            rows.append(dict(env, grammar=name, dfa_states=dfa.num_states(), threads=threads,
                             total_ms_median=round(statistics.median(times), 1),
                             total_ms_min=round(min(times), 1), total_ms_max=round(max(times), 1),
                             runs=len(times)))
            print(rows[-1]["grammar"], threads, rows[-1]["total_ms_median"], "ms (min", rows[-1]["total_ms_min"], ")")
    write_csv(f"precompute_gpt2_{env['date']}.csv", rows)
