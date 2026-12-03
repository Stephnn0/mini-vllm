from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float = 1.0  # 0 means greedy
    top_p: float = 1.0
    max_tokens: int = 128
    ignore_eos: bool = False
    seed: int | None = None

    def __post_init__(self):
        assert self.temperature >= 0
        assert 0 < self.top_p <= 1
        assert self.max_tokens > 0
