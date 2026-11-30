"""Generate a GSM8K natural-text dataset with an arbitrary prefix-cache hit rate.

Output is a ShareGPT-format JSONL file (one record per line, matching
bench_serving custom dataset's line-by-line parser) consumable via:

    python3 -m sglang.benchmark.serving --backend sglang \
        --base-url http://127.0.0.1:30000 \
        --dataset-name custom --dataset-path gsm8k_r90.json \
        --num-prompts 40 --max-concurrency 40 \
        --sharegpt-output-len 1024 --cache-report

Shape of each prompt (token ids):

    [ shared prefix : repeat_rate * input_len tokens, identical within a group ]
    [ unique tail   : (1 - repeat_rate) * input_len tokens, per-request ]

The shared prefix is natural GSM8K QA text ("Question: ... Answer: ..." pairs,
same pool construction as sglang.test.ascend.e2e.gen_dataset_fixed_len), so the
radix/HiCache prefix hit rate ~= repeat_rate while draft-model acceptance stays
at natural-text level instead of collapsing on random tokens (the GSP dataset).

Steady-state hit ~= repeat_rate; the first request of each group is always a
miss because it creates the prefix.
"""

import argparse
import json
import random
from pathlib import Path

try:
    # Reuse the NPU harness pool construction when sglang is importable.
    from sglang.test.ascend.e2e.gen_dataset_fixed_len import format_qa, load_jsonl
except ImportError:

    def load_jsonl(path):
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def format_qa(item):
        return (
            f"Question: {item['question']}\n"
            f"Let's think step by step\nAnswer:\n{item['answer']}\n\n"
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model-path", required=True, help="Model path for the tokenizer")
    ap.add_argument(
        "--source-path",
        required=True,
        help="Local GSM8K jsonl (question/answer per line)",
    )
    ap.add_argument("--num-prompts", type=int, default=40)
    ap.add_argument("--input-len", type=int, default=65536, help="Target input tokens")
    ap.add_argument("--output-len", type=int, default=1024, help="Target output tokens")
    ap.add_argument(
        "--repeat-rate",
        type=float,
        default=0.0,
        help="Shared-prefix fraction in [0, 1); expected cache hit rate ~= it",
    )
    ap.add_argument(
        "--num-groups", type=int, default=1, help="Number of distinct shared prefixes"
    )
    ap.add_argument("--output-file", default="gsm8k_custom.json")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if not 0 <= args.repeat_rate < 1:
        ap.error("--repeat-rate must be in [0, 1)")
    if not Path(args.source_path).is_file():
        ap.error(f"--source-path not found: {args.source_path}")
    random.seed(args.seed)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    data = load_jsonl(args.source_path)
    if not data:
        ap.error(f"--source-path has no usable rows: {args.source_path}")

    # Shared QA-pool token stream (natural text), same construction as
    # gen_dataset_fixed_len.generate_gsm8k_shared_prefix_dataset.
    flat = []
    for item in data:
        flat.extend(tok.encode(format_qa(item), add_special_tokens=False))

    shared_len = int(args.input_len * args.repeat_rate)
    unique_len = args.input_len - shared_len
    num_groups = max(1, min(args.num_groups, args.num_prompts))

    def segment(offset, length):
        stream = flat * (length // len(flat) + 2)
        return stream[offset % len(flat) :][:length]

    # One distinct shared prefix per group, spread across the pool.
    shared_prefixes = [segment(g * 500, shared_len) for g in range(num_groups)]

    rows = []
    for i in range(args.num_prompts):
        g = i % num_groups
        item = data[i % len(data)]
        q_ids = tok.encode(
            f"Question: {item['question']}\nLet's think step by step\nAnswer:\n",
            add_special_tokens=False,
        )
        if len(q_ids) >= unique_len:
            unique_ids = q_ids[:unique_len]
        else:
            filler = segment((i + 1) * unique_len, unique_len - len(q_ids))
            unique_ids = q_ids + filler
        text = tok.decode(shared_prefixes[g] + unique_ids)
        rows.append(
            {
                "id": f"gsm8k_r{args.repeat_rate}_g{g}_{i}",
                "conversations": [
                    {"from": "human", "value": text},
                    {"from": "gpt", "value": item["answer"]},
                ],
            }
        )

    random.shuffle(rows)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} rows to {args.output_file}")
    print(
        f"input_len={args.input_len}, shared={shared_len} "
        f"({args.repeat_rate:.0%}), unique={unique_len}, groups={num_groups}"
    )
    print(
        f"Expected steady-state cache hit rate ~= {args.repeat_rate:.0%} "
        "(first request per group is a miss)"
    )
    print(
        f"Run bench_serving with --sharegpt-output-len {args.output_len} "
        "to fix the decode length"
    )


if __name__ == "__main__":
    main()
