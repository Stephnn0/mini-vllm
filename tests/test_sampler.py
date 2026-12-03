import torch

from minivllm.sampler import sample, top_p_filter
from minivllm.sampling_params import SamplingParams


def test_greedy_is_argmax():
    logits = torch.randn(4, 50)
    params = [SamplingParams(temperature=0)] * 4
    assert sample(logits, params, [None] * 4) == logits.argmax(-1).tolist()


def test_top_p_keeps_smallest_set_reaching_mass():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    out = top_p_filter(probs.clone(), torch.tensor([0.7]))
    # 0.5 alone is below 0.7, so 0.3 is needed too; the rest are dropped.
    assert torch.allclose(out, torch.tensor([[0.625, 0.375, 0.0, 0.0]]))


def test_top_p_one_keeps_everything():
    probs = torch.softmax(torch.randn(3, 20), -1)
    out = top_p_filter(probs.clone(), torch.ones(3))
    assert torch.allclose(out, probs)


def test_tiny_top_p_is_greedy():
    logits = torch.randn(8, 30)
    params = [SamplingParams(temperature=1.0, top_p=1e-6)] * 8
    assert sample(logits, params, [None] * 8) == logits.argmax(-1).tolist()


def test_seeded_sampling_is_deterministic():
    logits = torch.randn(2, 100)
    params = [SamplingParams(temperature=1.0)] * 2

    def run():
        gens = [torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)]
        return [sample(logits, params, gens) for _ in range(5)]

    assert run() == run()


def test_mixed_batch_greedy_rows_stay_greedy():
    logits = torch.randn(4, 30)
    params = [SamplingParams(temperature=0), SamplingParams(temperature=1.0)] * 2
    out = sample(logits, params, [None] * 4)
    greedy = logits.argmax(-1).tolist()
    assert out[0] == greedy[0] and out[2] == greedy[2]


def test_sampling_matches_distribution():
    torch.manual_seed(0)
    probs = torch.tensor([0.6, 0.3, 0.1])
    logits = probs.log().expand(20000, 3).clone()
    params = [SamplingParams(temperature=1.0)] * 20000
    counts = torch.bincount(torch.tensor(sample(logits, params, [None] * 20000)), minlength=3)
    assert torch.allclose(counts / 20000, probs, atol=0.02)
