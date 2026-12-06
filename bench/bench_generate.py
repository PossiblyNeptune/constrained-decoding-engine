"""End-to-end generation benchmark: unconstrained vs constrained decoding.

With the default tiny model the forward pass is almost free, so this mostly shows the
per-step masking overhead; run with a real model (--model) to see the share that
matters. Output: results/generate_<model>_<date>.csv

Usage: python bench/bench_generate.py [--model sshleifer/tiny-gpt2] [--runs 10]
"""
import argparse
import statistics

import cdengine as cd
from cdengine.hf import AdditiveMasks, generate
from cdengine.vocab import Vocab
from common import environment, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sshleifer/tiny-gpt2")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    vocab = Vocab.from_tokenizer(tok, model.config.vocab_size)
    env = environment()

    schema = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 8},
              "pop": {"enum": [1000, 20000, 350000]}, "coastal": {"type": "boolean"}},
              "required": ["city", "pop", "coastal"]}
    cases = {
        "unconstrained": None,
        "date_regex": cd.compile_regex(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
        "json_schema": cd.compile_schema(schema),
    }
    rows = []
    # Warm-up so first-call overheads (allocator, imports) are not charged to a case.
    generate(model, tok, "Output:", None, max_new_tokens=4)
    for name, dfa in cases.items():
        cache = cd.MaskCache(dfa, vocab.trie) if dfa is not None else None
        masks = AdditiveMasks(cache, model.config.vocab_size) if dfa is not None else None
        gens = [generate(model, tok, "Output:", dfa, vocab=vocab, cache=cache, masks=masks,
                         max_new_tokens=args.max_new_tokens, temperature=1.0, seed=i)
                for i in range(args.runs)]
        steps = sum(g.steps for g in gens)
        total = sum(g.total_seconds for g in gens)
        mask = sum(g.mask_seconds for g in gens)
        row = {"model": args.model, "case": name, "runs": args.runs, "tokens": steps,
               "tokens_per_s": round(steps / total, 1),
               "mask_share_pct": round(100 * mask / total, 1),
               "mask_us_per_token": round(1e6 * mask / steps, 1) if dfa is not None else 0,
               "complete_pct": round(100 * sum(g.complete for g in gens) / len(gens), 1)
               if dfa is not None else "", **env}
        rows.append(row)
        print({k: row[k] for k in ("case", "tokens", "tokens_per_s", "mask_share_pct",
                                   "mask_us_per_token", "complete_pct")})
    write_csv(f"generate_{args.model.replace('/', '_')}_{env['date']}.csv", rows)


if __name__ == "__main__":
    main()
