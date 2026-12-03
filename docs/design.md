# minivllm — Design

*Status: draft for approval · 2026-12-03 · Author: Estefano Viteri*

## 1. Intent

**Mini-vLLM with a paged KV cache, continuous batching and prefix caching, benchmarked for throughput against HF `generate`.**

A small, readable reimplementation of vLLM's core architecture as a Python library. The point is to understand, and be able to explain, the components that make an LLM serving engine work: paged KV cache, prefix caching, continuous batching scheduler, model runner, sampler and engine loop.

Success looks like:
- Greedy output matches Hugging Face `generate()` token for token.
- The engine serves many concurrent prompts with continuous batching and measurably beats HF `generate` on throughput.
- Prompts that share a prefix (e.g. a common system prompt) reuse cached KV blocks, and the benchmark shows the gain.
- Every component is small enough to explain on a whiteboard.

## 2. Goals / non-goals / anti-goals

**Goals**
- A library API: `LLM(model).generate(prompts, SamplingParams)`.
- Paged KV cache with block tables (PagedAttention concept).
- Automatic prefix caching: full KV blocks are shared across sequences by content hash.
- A continuous-batching scheduler with preemption.
- Our own model forward pass for one architecture (Qwen2 / Llama-style).
- Tests and CI, plus a throughput benchmark against HF `generate` with a results table in the README.

**Non-goals (v1)**
- CLI or HTTP server. *(Possible later milestone: a thin FastAPI wrapper.)*
- Custom CUDA/Triton kernels. *(Planned later chapter.)*
- Multi-GPU / tensor parallelism, quantization, LoRA, speculative decoding, beam search.
- Supporting more than one model architecture.

**Anti-goals (failure even if it "works")**
- Core logic hidden inside library calls (HF cache classes, FlashInfer). If the interesting part is someone else's code, the project failed.
- Clever code that can't be explained. Readability beats speed.
- Building it all in one go. It is built method by method, with a commit per step.

## 3. Constraints
- **Language:** Python 3.11+, PyTorch. Deps: `torch`, `transformers` (tokenizer and reference output only), `safetensors`, `pytest`.
- **Hardware:** Linux GPU server, 2× RTX 3060 12 GB (Ampere, bf16 ok). v1 uses a single GPU.
- **CPU-testable core:** block manager, scheduler and sampler must run and be tested without a GPU.
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (small, Llama-style with GQA, fits easily).

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A ✅** | Own model code + paged attention in plain PyTorch (index/gather) | Everything visible and testable; slow attention, which is fine for learning. Triton kernel is a natural later upgrade. |
| B | HF model with attention patched to use our cache | Less code up front, but we fight HF internals and the core stays hidden. |
| C | Own model + FlashInfer/flash-attn paged kernels | Closest to real vLLM speed, but the key part becomes a library call; install friction on Ampere. |

**Chosen: A.** It keeps every component ours and leaves A → Triton → compare-to-C as an upgrade story.

**Packaging:** library only (no CLI in v1).

## 5. Architecture

```
LLM.generate(prompts)
   └── engine loop: while unfinished:
         scheduler.schedule()        → which seqs run this step, prefill or decode
         model_runner.run(seqs)      → one batched forward pass → logits
         sampler.sample(logits)      → next token per seq
         scheduler.postprocess(...)  → append tokens, finish/free seqs
```

### Package layout
```
minivllm/
  __init__.py          # exports LLM, SamplingParams
  config.py            # EngineConfig
  sampling_params.py   # SamplingParams
  sequence.py          # Sequence, SequenceStatus
  block_manager.py     # BlockManager (paged KV memory accounting)
  scheduler.py         # Scheduler (continuous batching + preemption)
  model/qwen2.py       # our Qwen2 forward pass + weight loading
  attention.py         # paged attention (store KV into slots, attend via block tables)
  model_runner.py      # builds batch tensors, owns KV cache tensors, runs model
  sampler.py           # greedy / temperature / top-p
  llm.py               # LLM class + engine loop
tests/
benchmarks/bench_throughput.py
docs/design.md
```

### Components and interfaces

**EngineConfig**: `model`, `block_size=16`, `enable_prefix_caching=True`, `num_kv_blocks` (computed from free GPU memory × `gpu_memory_utilization=0.85`, or set explicitly), `max_num_seqs=64`, `max_num_batched_tokens=4096`, `max_model_len=2048`, `dtype=bfloat16`.

**SamplingParams**: `temperature=1.0` (0 means greedy), `top_p=1.0`, `max_tokens=128`, `ignore_eos=False`, `seed=None`.

**Sequence**: `seq_id`, `token_ids`, `num_prompt_tokens`, `num_cached_tokens`, `status ∈ {WAITING, RUNNING, FINISHED}`, `block_table: list[int]`, `sampling_params`. Helpers: `len`, `num_blocks_needed(block_size)`, `last_token`, `completion_token_ids`.

**BlockManager(num_blocks, block_size, enable_prefix_caching=True)**: pure Python, no torch.
- Each block has `ref_count`, `token_ids` and `hash` (`-1` until the block is full).
- `can_allocate(seq) -> bool`; `allocate(seq)` assigns blocks for the whole prompt. For each **full** prompt block it computes `hash(prev_block_hash, block_token_ids)`; if `hash_to_block` has a match with the same tokens, it reuses that block (`ref_count += 1`) and adds `block_size` to `seq.num_cached_tokens`. The first miss stops reuse for the rest of the prompt.
- `can_append(seq) -> bool`; `append_slot(seq)` adds a new block when the last block is full, and registers a block's hash once it fills during decode, so generated text can be reused too.
- `free(seq)` decrements ref counts. Blocks reaching 0 go back to the free list **but keep their hash**, so a later request can still hit them. A block's old hash is dropped only when it is actually reallocated (oldest-freed first).
- `num_free_blocks`.
- Invariants: `ref_count` equals the number of sequences whose block table contains the block; a block is in the free list iff `ref_count == 0`.
- If the whole prompt is cached, the last block is still recomputed so there is at least one token to produce logits from.

**Scheduler(config, block_manager)**: pure Python.
- `add(seq)` puts it in the waiting queue (FCFS).
- `schedule() -> (list[Sequence], is_prefill: bool)`:
  1. If waiting seqs exist and fit (blocks, `max_num_seqs`, `max_num_batched_tokens`, counting only uncached tokens), admit them and return a **prefill** batch.
  2. Otherwise return a **decode** batch of all running seqs. If a running seq can't get a slot, **preempt** the most recently admitted running seq: free its blocks and move it to the front of waiting (recompute-style preemption, no swapping).
  - Prefill and decode are never mixed in one step (simplification, documented).
- `postprocess(seqs, new_token_ids)` appends tokens and marks FINISHED on EOS (unless `ignore_eos`), `max_tokens` or `max_model_len`, then frees blocks.
- `is_finished() -> bool`.

**KV cache** (owned by ModelRunner): per layer, `k_cache, v_cache: [num_kv_blocks, block_size, num_kv_heads, head_dim]`. A token at logical position `p` of a seq lives at slot `block_table[p // block_size] * block_size + p % block_size`.

**ModelRunner**
- `prepare_prefill(seqs)` → flattened `input_ids`, `positions` and `slot_mapping` for the **uncached** tokens only, plus `cu_seqlens_q`, `cu_seqlens_k` and block tables (needed when some of the prompt is cached).
- `prepare_decode(seqs)` → `input_ids` (last tokens), `positions`, `slot_mapping`, padded `block_tables`, `context_lens`.
- `run(seqs, is_prefill) -> logits[num_seqs, vocab]` (only the last position per seq).
- Profiles memory at startup to size `num_kv_blocks`.

**attention.py**
- `store_kv(k, v, k_cache, v_cache, slot_mapping)` scatters new K/V into slots.
- Prefill: new tokens attend causally to the cached prefix plus themselves. With no cache hit this is plain causal attention over the prompt (`scaled_dot_product_attention`); with a hit, K/V for the full context are gathered from the cache through the block table and the causal mask is offset by `num_cached_tokens`. Varlen via a per-seq loop.
- Decode: gather each seq's K/V from the cache through its block table up to `context_len`, then single-query attention. GQA handled by repeating KV heads.

**model/qwen2.py**: embedding → N × (RMSNorm → attention with RoPE, QKV bias → residual → RMSNorm → SwiGLU MLP → residual) → final norm → LM head (tied). Loads weights from HF safetensors by name mapping.

**Sampler**: temperature scaling, top-p filtering, `torch.multinomial`; greedy when temperature is 0. Per-seq params in one batch.

**LLM**: `__init__(model, **config)` loads tokenizer, model, KV cache. `generate(prompts: list[str] | str, params) -> list[RequestOutput(prompt, text, token_ids)]` adds all seqs and runs `step()` until the scheduler is finished. `step()` is public so a server can drive it later.

## 6. Code style
- **Simple and direct.** Plain functions and a few small classes. No base classes, registries, factories or plugin systems. An abstraction only gets added when a second real user of it exists.
- **Flat.** One module per component as listed above; no deep package nesting.
- **Short.** Target ~1,000–1,500 lines for the whole library. If a file grows past ~300 lines, question it.
- **Comments only where the "why" isn't obvious** (e.g. slot-mapping math, preemption policy).
- **Type hints on public functions only.** No defensive checks for impossible states; assert real invariants.
- **Naming follows vLLM** where a concept exists there (block table, slot mapping, prefill/decode).

## 7. Testing
- **Unit (CPU, run in CI):** BlockManager allocate/append/free and the ref-count invariants; prefix caching: shared prefix reuses blocks, a partial last block is never shared, a freed block is still hit until reallocated, a reallocated block drops its old hash; Scheduler admission limits, prefill-then-decode order, preemption and re-admission, finish conditions; Sampler greedy = argmax, top-p mask correctness, seeded determinism.
- **Correctness (GPU, marked `@pytest.mark.gpu`, skipped in CI):** our Qwen2 logits ≈ HF logits for the same input (atol on bf16); greedy `LLM.generate` equals HF `generate` token for token, for single and batched prompts; preemption gives identical output (force a tiny `num_kv_blocks`); output with prefix caching on equals output with it off.
- **CI:** GitHub Actions running `pytest -m "not gpu"` and `ruff`.

## 8. Benchmark
`benchmarks/bench_throughput.py`: throughput against HF `generate` on the same GPU, same model, same prompts.
- **Workload 1, random:** 200 prompts, random lengths 64–512, `max_tokens` 128, `ignore_eos`.
- **Workload 2, shared prefix:** 200 prompts sharing a ~1,000-token system prompt plus a short unique question.
- **Systems:** HF `generate` (static batches, padded), minivllm with prefix caching off, minivllm with it on. Optional: real vLLM as a reference point.
- **Report:** requests/s, output tokens/s, total time, and prefix cache hit rate. Results table goes in the README with hardware listed.

## 9. Milestones (one commit per step)
1. Repo skeleton: `pyproject.toml`, package, CI, `SamplingParams`, `Sequence`, `EngineConfig`.
2. BlockManager + tests.
3. Scheduler + tests.
4. Sampler + tests.
5. Qwen2 model (contiguous attention first) and weight loading; match HF logits.
6. Paged attention + KV cache + ModelRunner; match HF greedy output.
7. Prefix caching in BlockManager + prefill over cached context; tests for on = off output.
8. `LLM` engine loop; batched generate; preemption test.
9. Throughput benchmark against HF `generate` + README results.
10. *(Later)* Triton paged-attention kernel, CUDA graphs, FastAPI server, tensor parallel across 2 GPUs.

## 10. Default choices
- Model: Qwen2.5-0.5B-Instruct; bf16; block_size 16.
- No mixing of prefill and decode in a step; recompute-only preemption; FCFS.
- Prefix caching shares only full blocks, keyed by a chained hash; freed blocks are evicted oldest-first.
- Package name `minivllm`; tokenizer comes from `transformers`.
- Benchmark lives as a script, not a CLI.
