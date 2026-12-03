import torch

from minivllm.sampling_params import SamplingParams


def top_p_filter(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Zero out tokens outside the smallest set whose probability mass reaches top_p."""
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    # Mass strictly before each token; the token that crosses top_p is still kept.
    mass_before = sorted_probs.cumsum(dim=-1) - sorted_probs
    sorted_probs[mass_before >= top_p[:, None]] = 0
    filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def sample(
    logits: torch.Tensor,
    params: list[SamplingParams],
    generators: list[torch.Generator | None],
) -> list[int]:
    logits = logits.float()
    greedy = logits.argmax(dim=-1)
    if all(p.temperature == 0 for p in params):
        return greedy.tolist()

    device = logits.device
    temperature = torch.tensor([p.temperature or 1.0 for p in params], device=device)
    top_p = torch.tensor([p.top_p for p in params], device=device)
    probs = top_p_filter(torch.softmax(logits / temperature[:, None], dim=-1), top_p)

    # Exponential-race sampling: argmax(p / E) with E ~ Exp(1) picks token i with
    # probability p_i. It samples the whole batch at once, and seeded rows just draw
    # their own noise from their own generator.
    noise = torch.empty_like(probs).exponential_()
    for i, gen in enumerate(generators):
        if gen is not None:
            noise[i].exponential_(generator=gen)
    sampled = (probs / noise).argmax(dim=-1)

    is_greedy = torch.tensor([p.temperature == 0 for p in params], device=device)
    return torch.where(is_greedy, greedy, sampled).tolist()
