# mini-vllm

A small, readable reimplementation of vLLM's core architecture in plain PyTorch:
paged KV cache, automatic prefix caching, a continuous-batching scheduler with
preemption, and our own Qwen2 forward pass, benchmarked against Hugging Face `generate`.

Greedy output matches HF `generate` token for token. Every component is small enough to explain
on a whiteboard: the whole library is about 800 lines.

```python
from minivllm import LLM, SamplingParams

llm = LLM("Qwen/Qwen2.5-0.5B-Instruct")
outputs = llm.generate(
    ["The capital of France is", "def fibonacci(n):"],
    SamplingParams(temperature=0, max_tokens=64),
)
print(outputs[0].text)
```

## How it works

```
LLM.generate(prompts)
  └── while unfinished:
        scheduler.schedule()        which sequences run this step: a prefill or a decode batch
        model_runner.run(seqs)      one batched forward pass through the paged KV cache
        sample(logits)              next token per sequence
        scheduler.postprocess(...)  append tokens, finish and free sequences
```

| File | What it does |
|---|---|
| `block_manager.py` | Hands out fixed-size KV blocks (16 tokens) and tracks ref counts. Full blocks are registered by a chained content hash, so prompts sharing a prefix share KV blocks. Freed blocks keep their hash until reused (oldest-freed first). |
| `scheduler.py` | Continuous batching. Admits waiting requests (FCFS) under seq/token/memory limits, otherwise decodes all running ones. Out of memory → preempts the newest sequence and recomputes it later. |
| `model_runner.py` | Owns the KV cache, sizes it by profiling GPU memory, and flattens a batch into `input_ids`, `positions`, `slot_mapping` and block tables. |
| `attention.py` | Paged attention: scatter new K/V into slots, then attend by gathering K/V through each sequence's block table. Prefill over a cached prefix uses a shifted causal mask. |
| `model/qwen2.py` | Qwen2 forward pass (RMSNorm, RoPE, GQA, SwiGLU) loading HF safetensors by name. |
| `sampler.py` | Greedy, temperature and top-p, with per-request seeds. |
| `llm.py` | `LLM.generate` / `LLM.step` engine loop. |

A token at position `p` lives in KV slot `block_table[p // block_size] * block_size + p % block_size`.

Simplifications versus vLLM, on purpose: prefill and decode never share a step, preemption is
recompute-only (no swapping), and attention is plain PyTorch rather than a custom kernel.
See [docs/design.md](docs/design.md).

## Benchmark

```bash
python benchmarks/bench_throughput.py --workload random
python benchmarks/bench_throughput.py --workload shared-prefix
```

- **random**: 200 prompts of 64–512 random tokens, 128 output tokens each (`ignore_eos`).
- **shared-prefix**: 200 prompts sharing a 1,000-token prefix plus a short unique tail.
- HF `generate` runs static, left-padded batches of 32.

Results on RTX 3060 12 GB, bf16: *pending*.

| workload | system | total time (s) | requests/s | output tokens/s | prefix cache hit rate |
|---|---|---|---|---|---|
| random | HF generate | | | | - |
| random | minivllm (no prefix cache) | | | | |
| random | minivllm | | | | |
| shared-prefix | HF generate | | | | - |
| shared-prefix | minivllm (no prefix cache) | | | | |
| shared-prefix | minivllm | | | | |

## Development

```bash
pip install -e ".[dev]"
pytest -m "not gpu"   # CPU unit tests: block manager, scheduler, sampler
pytest                # also runs model tests against HF (CUDA if available, else CPU fp32)
```

Tests marked `gpu` download Qwen2.5-0.5B and compare against Hugging Face: logits, greedy
generation (single and batched), output under preemption, and prefix caching on vs off.
