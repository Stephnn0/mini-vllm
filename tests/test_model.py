import pytest
import torch

from minivllm.block_manager import BlockManager
from minivllm.config import EngineConfig
from minivllm.model_runner import ModelRunner
from minivllm.sequence import Sequence

pytestmark = pytest.mark.gpu

PROMPTS = [
    "The capital of France is Paris, and the capital of Spain is",
    "def fibonacci(n):",
    "Once upon a time",
]


@pytest.fixture(scope="module")
def runner(model_name, device, dtype):
    config = EngineConfig(
        model=model_name,
        device=device.type,
        dtype=str(dtype).removeprefix("torch."),
        num_kv_blocks=256,
        enable_prefix_caching=False,
    )
    return ModelRunner(config)


def atol(dtype):
    return 1e-3 if dtype == torch.float32 else 0.5


@torch.inference_mode()
def test_prefill_logits_match_hf(runner, hf_model, tokenizer, device, dtype):
    bm = BlockManager(runner.num_kv_blocks, runner.block_size)
    seqs = [Sequence(tokenizer(p).input_ids) for p in PROMPTS]
    for seq in seqs:
        bm.allocate(seq)
    logits = runner.run(seqs, is_prefill=True)
    for seq, row in zip(seqs, logits):
        expected = hf_model(torch.tensor([seq.token_ids], device=device)).logits[0, -1].float()
        assert (row - expected).abs().max() < atol(dtype)


@torch.inference_mode()
def test_greedy_decode_matches_hf(runner, hf_model, tokenizer, device):
    # Batched prefill, then batched decode steps through the paged cache.
    bm = BlockManager(runner.num_kv_blocks, runner.block_size)
    prompts = [tokenizer(p).input_ids for p in PROMPTS]
    seqs = [Sequence(ids) for ids in prompts]
    for seq in seqs:
        bm.allocate(seq)
    logits = runner.run(seqs, is_prefill=True)
    for _ in range(20):
        for seq, token in zip(seqs, logits.argmax(-1).tolist()):
            seq.append_token(token)
            bm.append_slot(seq)
        logits = runner.run(seqs, is_prefill=False)

    for ids, seq in zip(prompts, seqs):
        expected = hf_model.generate(
            torch.tensor([ids], device=device),
            max_new_tokens=20,
            do_sample=False,
            repetition_penalty=1.0,
            top_k=None,
            top_p=None,
            temperature=None,
        )[0].tolist()
        assert seq.token_ids == expected


@torch.inference_mode()
def test_prefill_over_cached_prefix_matches_hf(runner, hf_model, tokenizer, device, dtype):
    bm = BlockManager(runner.num_kv_blocks, runner.block_size, enable_prefix_caching=True)
    system = "You are a helpful assistant. Answer briefly and precisely. " * 4
    a = Sequence(tokenizer(system + "What is 2+2?").input_ids)
    b = Sequence(tokenizer(system + "Name a prime number.").input_ids)
    bm.allocate(a)
    runner.run([a], is_prefill=True)
    bm.allocate(b)
    assert b.num_cached_tokens >= 2 * runner.block_size

    logits = runner.run([b], is_prefill=True)[0]
    expected = hf_model(torch.tensor([b.token_ids], device=device)).logits[0, -1].float()
    assert (logits - expected).abs().max() < atol(dtype)
