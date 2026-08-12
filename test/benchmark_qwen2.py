import argparse
import json
import os
import platform
import statistics
import sys
import time

import psutil
from transformers import AutoTokenizer

import llaisys


def process_rss_bytes():
    return psutil.Process(os.getpid()).memory_info().rss


def main():
    parser = argparse.ArgumentParser(description="Benchmark the CPU Qwen2 backend")
    parser.add_argument("--model", required=True, help="Local model snapshot directory")
    parser.add_argument("--prompt", default="Who are you?")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", help="Optional JSON result path")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.repeat <= 0:
        parser.error("--max-new-tokens and --repeat must be positive")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    prompt_tokens = tokenizer.encode(prompt_text)

    rss_before_load = process_rss_bytes()
    load_start = time.perf_counter()
    model = llaisys.models.Qwen2(args.model, llaisys.DeviceType.CPU)
    load_seconds = time.perf_counter() - load_start
    rss_after_load = process_rss_bytes()

    runs = []
    for _ in range(args.repeat):
        model.reset()
        prefill_start = time.perf_counter()
        next_token = model.infer(prompt_tokens)
        prefill_seconds = time.perf_counter() - prefill_start
        generated = [next_token]

        decode_start = time.perf_counter()
        while (
            len(generated) < args.max_new_tokens
            and generated[-1] not in model.eos_token_ids
        ):
            generated.append(model.infer([generated[-1]]))
        decode_seconds = time.perf_counter() - decode_start
        decode_tokens = max(0, len(generated) - 1)
        runs.append(
            {
                "generated_tokens": len(generated),
                "stopped_on_eos": generated[-1] in model.eos_token_ids,
                "prefill_seconds": prefill_seconds,
                "decode_seconds": decode_seconds,
                "decode_tokens_per_second": (
                    decode_tokens / decode_seconds if decode_seconds > 0 else None
                ),
                "generated_token_ids": generated,
            }
        )

    if any(run["generated_token_ids"] != runs[0]["generated_token_ids"] for run in runs[1:]):
        raise RuntimeError("Greedy generation was not deterministic across repeats")
    rss_after_inference = process_rss_bytes()
    decode_throughputs = [
        run["decode_tokens_per_second"]
        for run in runs
        if run["decode_tokens_per_second"] is not None
    ]

    result = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "prompt_tokens": len(prompt_tokens),
        "repeat": args.repeat,
        "load_seconds": load_seconds,
        "median_prefill_seconds": statistics.median(
            run["prefill_seconds"] for run in runs
        ),
        "median_decode_tokens_per_second": (
            statistics.median(decode_throughputs) if decode_throughputs else None
        ),
        "rss_before_load_bytes": rss_before_load,
        "rss_after_load_bytes": rss_after_load,
        "rss_after_inference_bytes": rss_after_inference,
        "runs": runs,
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as output:
            output.write(rendered + "\n")


if __name__ == "__main__":
    main()
