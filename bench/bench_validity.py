"""How often does a real model produce schema-valid JSON with and without constraints?

Sampling at temperature T over several seeds. 'Unconstrained' output is cut at the first newline
(the few-shot prompt makes the model continue with more examples) and counted valid if it parses as
JSON and validates against the schema. 'Constrained' is checked the same way. Raw outputs are saved.
Output: results/validity_<model>_<oneshot|zeroshot>_<date>.csv (summary) and .jsonl (every output).

Usage: python bench/bench_validity.py [--model Qwen/Qwen2.5-0.5B] [--seeds 10] [--temperature 1.0]
"""
import argparse
import json

import jsonschema

import cdengine as cd
from cdengine.hf import generate
from cdengine.vocab import Vocab
from common import RESULTS, environment, write_csv

SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string", "minLength": 1, "maxLength": 24},
    "age": {"enum": [18, 25, 31, 40, 55, 70]},
    "hobbies": {"type": "array", "items": {"type": "string", "maxLength": 16}, "minItems": 1, "maxItems": 3}},
    "required": ["name", "age", "hobbies"], "additionalProperties": False}
PROMPT = ('Extract people as JSON.\nText: Bo is 25 and likes tennis.\n'
          'JSON: {"name":"Bo","age":25,"hobbies":["tennis"]}\n'
          'Text: Ana is 31 and loves chess and hiking.\nJSON:')


ZERO_SHOT = 'Ana is 31 and loves chess and hiking. Her details as a JSON object with name, age and hobbies:'


def valid(text: str) -> bool:
    first = text.strip().split("\n")[0]
    try:
        jsonschema.validate(json.loads(first), SCHEMA)
        return True
    except (ValueError, jsonschema.ValidationError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--zero-shot", action="store_true", help="no example in the prompt (harder for the model)")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model).eval()
    vocab = Vocab.from_tokenizer(tok, model.config.vocab_size)
    dfa = cd.compile_schema(SCHEMA)
    env = environment()
    log = open(RESULTS / f"validity_{a.model.replace('/', '_')}_{'zero' if a.zero_shot else 'one'}shot_{env['date']}.jsonl", "w")
    counts = {"unconstrained": 0, "constrained": 0}
    for seed in range(a.seeds):
        for name, d in (("unconstrained", None), ("constrained", dfa)):
            g = generate(model, tok, ZERO_SHOT if a.zero_shot else PROMPT, d, vocab=vocab, max_new_tokens=a.max_new_tokens,
                         temperature=a.temperature, seed=seed)
            ok = valid(g.text)
            counts[name] += ok
            log.write(json.dumps({"seed": seed, "case": name, "valid": ok, "text": g.text}) + "\n")
            log.flush()
    log.close()
    rows = [dict(env, model=a.model, prompt="zero-shot" if a.zero_shot else "one-shot", case=k, seeds=a.seeds, temperature=a.temperature,
                 max_new_tokens=a.max_new_tokens, valid=v, valid_pct=round(100 * v / a.seeds, 1))
            for k, v in counts.items()]
    write_csv(f"validity_{a.model.replace('/', '_')}_{'zero' if a.zero_shot else 'one'}shot_{env['date']}.csv", rows)
    print(rows)


if __name__ == "__main__":
    main()
