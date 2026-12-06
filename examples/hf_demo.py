"""Constrained generation with a real Hugging Face model.

  python examples/hf_demo.py --regex "[0-9]{4}-[0-9]{2}-[0-9]{2}" --prompt "Today's date is"
  python examples/hf_demo.py --schema examples/person.schema.json \
      --prompt "Extract the person: Ana, 31, loves chess. JSON:" --model Qwen/Qwen2.5-0.5B-Instruct

The default model (sshleifer/tiny-gpt2) is a random tiny network: the output is always valid
but meaningless. Use a real model (for example a ~0.5B instruction model) for sensible text.
"""
import argparse
import json

import cdengine as cd
from cdengine.hf import generate
from cdengine.vocab import Vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sshleifer/tiny-gpt2")
    ap.add_argument("--prompt", default="Output:")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--regex")
    g.add_argument("--schema", help="path to a JSON schema file")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recursive", action="store_true",
                    help="compile the schema to a context-free grammar (needed for recursive $ref)")
    ap.add_argument("--unconstrained", action="store_true", help="also show the baseline output")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model).eval()

    dfa = grammar = None
    if a.regex:
        dfa = cd.compile_regex(a.regex)
        print(f"automaton: {dfa.num_states()} states")
    else:
        with open(a.schema) as f:
            schema = json.load(f)
        if a.recursive:
            from cdengine.cfg import NativeMatcher
            grammar = NativeMatcher(cd.compile_schema_grammar(schema))
            print("compiled to a context-free grammar (Earley matcher)")
        else:
            dfa = cd.compile_schema(schema)
            print(f"automaton: {dfa.num_states()} states")

    vocab = Vocab.from_tokenizer(tok, model.config.vocab_size)
    out = generate(model, tok, a.prompt, dfa, grammar=grammar, vocab=vocab, max_new_tokens=a.max_new_tokens,
                   temperature=a.temperature, seed=a.seed)
    print("constrained  :", out.text)
    print(f"complete={out.complete}  {out.steps} tokens  {out.tokens_per_second:.1f} tok/s  "
          f"mask share {100 * out.mask_seconds / out.total_seconds:.1f}%")
    if a.unconstrained:
        base = generate(model, tok, a.prompt, None, max_new_tokens=a.max_new_tokens,
                        temperature=a.temperature, seed=a.seed)
        print("unconstrained:", base.text)
        print(f"{base.steps} tokens  {base.tokens_per_second:.1f} tok/s")


if __name__ == "__main__":
    main()
