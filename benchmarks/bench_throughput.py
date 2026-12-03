"""Offline throughput: minivllm vs Hugging Face generate on the same model and prompts.

python benchmarks/bench_throughput.py --workload random
python benchmarks/bench_throughput.py --workload shared-prefix
"""

import argparse
import gc
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minivllm import LLM, SamplingParams

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def make_prompts(workload: str, num_prompts: int, vocab_size: int, seed: int = 0):
    # Random token ids, so prompt lengths are exact and no tokenizer work is timed.
    rng = random.Random(seed)

    def tokens(n):
        return [rng.randrange(vocab_size) for _ in range(n)]

    if workload == "random":
        return [tokens(rng.randint(64, 512)) for _ in range(num_prompts)]
    system = tokens(1000)
    return [system + tokens(rng.randint(16, 48)) for _ in range(num_prompts)]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_hf(prompts, max_tokens, batch_size, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    pad = tokenizer.pad_token_id

    def generate(batch):
        # Static batching: left-pad to the longest prompt and run the batch to completion.
        width = max(len(p) for p in batch)
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in batch], device=device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in batch], device=device)
        model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_tokens,
            min_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=pad,
            repetition_penalty=1.0,
            top_k=None,
            top_p=None,
            temperature=None,
        )

    with torch.inference_mode():
        generate(prompts[:2])  # warmup
        sync()
        start = time.perf_counter()
        for i in range(0, len(prompts), batch_size):
            generate(prompts[i : i + batch_size])
        sync()
        elapsed = time.perf_counter() - start
    return elapsed, None


def run_minivllm(prompts, max_tokens, prefix_caching, device, dtype, num_kv_blocks):
    llm = LLM(
        MODEL,
        device=device,
        dtype=dtype,
        enable_prefix_caching=prefix_caching,
        num_kv_blocks=num_kv_blocks,
    )
    params = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
    llm.generate([[1, 2, 3]], SamplingParams(temperature=0, max_tokens=4))  # warmup
    llm.num_prompt_tokens = llm.num_cached_tokens = 0
    sync()
    start = time.perf_counter()
    llm.generate(prompts, params)
    sync()
    elapsed = time.perf_counter() - start
    return elapsed, llm.prefix_cache_hit_rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=["random", "shared-prefix"], default="random")
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--hf-batch-size", type=int, default=32)
    parser.add_argument("--systems", default="hf,minivllm-nocache,minivllm")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default=None, help="default: bfloat16 on cuda, float32 on cpu")
    parser.add_argument("--num-kv-blocks", type=int, default=None)
    args = parser.parse_args()
    dtype = args.dtype or ("bfloat16" if args.device == "cuda" else "float32")

    vocab_size = AutoTokenizer.from_pretrained(MODEL).vocab_size
    prompts = make_prompts(args.workload, args.num_prompts, vocab_size)
    num_output_tokens = len(prompts) * args.max_tokens
    gpu = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    print(
        f"{MODEL} | {gpu} | {dtype} | workload={args.workload} | {len(prompts)} prompts, "
        f"{sum(map(len, prompts))} prompt tokens, {args.max_tokens} output tokens each\n"
    )

    results = []
    for system in args.systems.split(","):
        if system == "hf":
            elapsed, hits = run_hf(
                prompts, args.max_tokens, args.hf_batch_size, args.device, getattr(torch, dtype)
            )
        else:
            elapsed, hits = run_minivllm(
                prompts,
                args.max_tokens,
                system == "minivllm",
                args.device,
                dtype,
                args.num_kv_blocks,
            )
        free_memory()  # the system's model and KV cache went out of scope with its run
        results.append((system, elapsed, hits))
        print(f"done: {system} in {elapsed:.1f}s")

    print("\n| system | total time (s) | requests/s | output tokens/s | prefix cache hit rate |")
    print("|---|---|---|---|---|")
    for system, elapsed, hits in results:
        hit = "-" if hits is None else f"{hits:.0%}"
        print(
            f"| {system} | {elapsed:.1f} | {len(prompts) / elapsed:.2f} | "
            f"{num_output_tokens / elapsed:.0f} | {hit} |"
        )


if __name__ == "__main__":
    main()
