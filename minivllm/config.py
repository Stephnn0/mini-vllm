from dataclasses import dataclass


@dataclass
class EngineConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    block_size: int = 16
    enable_prefix_caching: bool = True
    # None means: size the KV cache from free GPU memory at startup.
    num_kv_blocks: int | None = None
    gpu_memory_utilization: float = 0.85
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 4096
    max_model_len: int = 2048
    dtype: str = "bfloat16"
    device: str | None = None  # None: cuda if available, else cpu

    def __post_init__(self):
        assert self.block_size > 0
        assert 0 < self.gpu_memory_utilization <= 1
        # A full-length prompt must fit in one prefill step.
        assert self.max_num_batched_tokens >= self.max_model_len
