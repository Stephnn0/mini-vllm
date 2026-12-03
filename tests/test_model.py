import pytest
import torch

from minivllm.model.qwen2 import load_model

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def model(model_name, device, dtype):
    return load_model(model_name, dtype, device)


@torch.inference_mode()
def test_logits_match_hf(model, hf_model, tokenizer, device, dtype):
    ids = tokenizer(
        "The capital of France is Paris, and the capital of Spain is", return_tensors="pt"
    )
    input_ids = ids.input_ids.to(device)
    expected = hf_model(input_ids).logits[0].float()

    positions = torch.arange(input_ids.shape[1], device=device)
    hidden = model(input_ids[0], positions)
    logits = model.compute_logits(hidden).float()

    atol = 1e-3 if dtype == torch.float32 else 0.5
    assert (logits - expected).abs().max() < atol
    assert torch.equal(logits.argmax(-1), expected.argmax(-1))
