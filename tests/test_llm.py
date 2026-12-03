import pytest

from minivllm import LLM, SamplingParams

pytestmark = pytest.mark.gpu

PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean:",
    "def quicksort(arr):",
    "List three colors:",
]
GREEDY = SamplingParams(temperature=0, max_tokens=24)


def make_llm(model_name, device, dtype, **kwargs):
    kwargs = {"num_kv_blocks": 256, **kwargs}
    return LLM(model_name, device=device.type, dtype=str(dtype).removeprefix("torch."), **kwargs)


@pytest.fixture(scope="module")
def llm(model_name, device, dtype):
    return make_llm(model_name, device, dtype)


def hf_greedy(hf_model, tokenizer, prompt, max_tokens, device):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    out = hf_model.generate(
        ids,
        max_new_tokens=max_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        top_k=None,
        top_p=None,
        temperature=None,
    )
    return out[0, ids.shape[1] :].tolist()


def test_single_prompt_matches_hf(llm, hf_model, tokenizer, device):
    [out] = llm.generate(PROMPTS[0], GREEDY)
    assert out.token_ids == hf_greedy(hf_model, tokenizer, PROMPTS[0], 24, device)
    assert out.text == tokenizer.decode(out.token_ids, skip_special_tokens=True)


def test_batch_matches_hf(llm, hf_model, tokenizer, device):
    outputs = llm.generate(PROMPTS, GREEDY)
    for prompt, out in zip(PROMPTS, outputs):
        assert out.token_ids == hf_greedy(hf_model, tokenizer, prompt, 24, device)


def test_preemption_gives_same_output(llm, model_name, device, dtype):
    params = SamplingParams(temperature=0, max_tokens=48)
    expected = [o.token_ids for o in llm.generate(PROMPTS, params)]
    # 8 blocks x 16 tokens = 128 slots; 4 sequences of ~55 tokens need ~16 blocks.
    tiny = make_llm(
        model_name, device, dtype, num_kv_blocks=8, max_model_len=128, max_num_batched_tokens=128
    )
    assert [o.token_ids for o in tiny.generate(PROMPTS, params)] == expected
    assert tiny.scheduler.num_preemptions > 0


def test_prefix_caching_on_equals_off(llm, model_name, device, dtype):
    system = "You are a careful assistant. Think step by step and answer concisely. " * 6
    prompts = [system + q for q in ["What is 7*8?", "Capital of Japan?", "Spell 'cat'."]]
    off = make_llm(model_name, device, dtype, enable_prefix_caching=False)
    expected = [o.token_ids for o in off.generate(prompts, GREEDY)]
    hits_before = llm.num_cached_tokens
    assert [o.token_ids for o in llm.generate(prompts, GREEDY)] == expected
    assert llm.num_cached_tokens > hits_before


def test_seeded_sampling_is_reproducible(llm):
    params = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=16, seed=123)
    a = llm.generate(PROMPTS[:2], params)
    b = llm.generate(PROMPTS[:2], params)
    assert [o.token_ids for o in a] == [o.token_ids for o in b]


def test_stops_at_eos(llm):
    params = SamplingParams(temperature=0, max_tokens=200)
    prompt = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say just the word: hello"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    [out] = llm.generate(prompt, params)
    assert len(out.token_ids) < 200
    assert out.token_ids[-1] in llm.scheduler.eos_token_ids


def test_kv_blocks_all_freed_after_generate(llm):
    llm.generate(PROMPTS, GREEDY)
    assert llm.block_manager.num_free_blocks == llm.model_runner.num_kv_blocks
    assert all(b.ref_count == 0 for b in llm.block_manager.blocks)
