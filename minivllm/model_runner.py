import torch

from minivllm.attention import AttnMetadata
from minivllm.config import EngineConfig
from minivllm.model.qwen2 import load_model
from minivllm.sequence import Sequence

# Without a GPU to profile, use a fixed cache: 512 blocks x 16 tokens = 8k tokens.
DEFAULT_CPU_KV_BLOCKS = 512


class ModelRunner:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.block_size = config.block_size
        self.device = torch.device(
            config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = getattr(torch, config.dtype)
        self.model = load_model(config.model, self.dtype, self.device)
        self.num_kv_blocks = config.num_kv_blocks or self._profile_num_kv_blocks()
        self._allocate_kv_cache(self.num_kv_blocks)

    def _block_bytes(self) -> int:
        c = self.model.config
        # K and V, for every layer, for block_size tokens.
        per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim
        return per_token * self.block_size * self.dtype.itemsize

    def _allocate_kv_cache(self, num_blocks: int) -> None:
        c = self.model.config
        shape = (
            2,
            c.num_hidden_layers,
            num_blocks,
            self.block_size,
            c.num_key_value_heads,
            c.head_dim,
        )
        self.kv_cache = torch.empty(shape, dtype=self.dtype, device=self.device)
        for i, layer in enumerate(self.model.model.layers):
            layer.self_attn.k_cache = self.kv_cache[0, i]
            layer.self_attn.v_cache = self.kv_cache[1, i]

    @torch.inference_mode()
    def _profile_num_kv_blocks(self) -> int:
        """Run the largest prefill we will ever schedule, measure peak memory, and give
        what is left of the budget to the KV cache."""
        if self.device.type != "cuda":
            return DEFAULT_CPU_KV_BLOCKS
        cfg = self.config
        num_seqs = max(1, min(cfg.max_num_seqs, cfg.max_num_batched_tokens // cfg.max_model_len))
        seq_len = cfg.max_num_batched_tokens // num_seqs
        blocks_per_seq = (seq_len + self.block_size - 1) // self.block_size
        # A temporary cache just big enough for the dummy batch.
        self._allocate_kv_cache(num_seqs * blocks_per_seq)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for i, seq in enumerate(seqs):
            seq.block_table = list(range(i * blocks_per_seq, (i + 1) * blocks_per_seq))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.run(seqs, is_prefill=True)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del self.kv_cache
        torch.cuda.empty_cache()

        _, total = torch.cuda.mem_get_info()
        available = total * cfg.gpu_memory_utilization - peak
        num_blocks = int(available // self._block_bytes())
        assert num_blocks > 0, "not enough GPU memory for the KV cache"
        return num_blocks

    def _slot(self, seq: Sequence, pos: int) -> int:
        # Logical position -> physical slot: which block holds it, then the offset in it.
        return seq.block_table[pos // self.block_size] * self.block_size + pos % self.block_size

    def _block_tables(self, seqs: list[Sequence]) -> torch.Tensor:
        width = max(len(seq.block_table) for seq in seqs)
        rows = [seq.block_table + [0] * (width - len(seq.block_table)) for seq in seqs]
        return self._tensor(rows)

    def _tensor(self, data) -> torch.Tensor:
        return torch.tensor(data, dtype=torch.long, device=self.device)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids, positions, slot_mapping = [], [], []
        cu_seqlens_q, cu_seqlens_k = [0], [0]
        for seq in seqs:
            # Only the uncached tail is computed; the cached prefix is already in KV blocks.
            start = seq.num_cached_tokens
            input_ids += seq.token_ids[start:]
            positions += range(start, len(seq))
            slot_mapping += [self._slot(seq, p) for p in range(start, len(seq))]
            cu_seqlens_q.append(cu_seqlens_q[-1] + len(seq) - start)
            cu_seqlens_k.append(cu_seqlens_k[-1] + len(seq))
        meta = AttnMetadata(
            is_prefill=True,
            slot_mapping=self._tensor(slot_mapping),
            block_tables=self._block_tables(seqs),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
        )
        return self._tensor(input_ids), self._tensor(positions), meta

    def prepare_decode(self, seqs: list[Sequence]):
        meta = AttnMetadata(
            is_prefill=False,
            slot_mapping=self._tensor([self._slot(seq, len(seq) - 1) for seq in seqs]),
            block_tables=self._block_tables(seqs),
            context_lens=self._tensor([len(seq) for seq in seqs]),
        )
        input_ids = self._tensor([seq.last_token for seq in seqs])
        positions = self._tensor([len(seq) - 1 for seq in seqs])
        return input_ids, positions, meta

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> torch.Tensor:
        """One forward pass; returns next-token logits [num_seqs, vocab]."""
        prepare = self.prepare_prefill if is_prefill else self.prepare_decode
        input_ids, positions, meta = prepare(seqs)
        hidden = self.model(input_ids, positions, meta)
        if is_prefill:
            # Only each sequence's last token predicts the next one.
            hidden = hidden[self._tensor(meta.cu_seqlens_q[1:]) - 1]
        return self.model.compute_logits(hidden).float()
