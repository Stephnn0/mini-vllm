from collections import deque

from minivllm.block_manager import BlockManager
from minivllm.config import EngineConfig
from minivllm.sequence import Sequence, SequenceStatus


class Scheduler:
    """Continuous batching: every step either admits waiting sequences (prefill) or
    advances all running sequences by one token (decode). Sequences join and leave the
    batch between steps instead of waiting for the whole batch to finish.
    """

    def __init__(self, config: EngineConfig, block_manager: BlockManager, eos_token_ids: set[int]):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_model_len = config.max_model_len
        self.eos_token_ids = eos_token_ids
        self.block_manager = block_manager
        self.waiting: deque[Sequence] = deque()
        # Kept in admission order, so the last one is the most recently admitted.
        self.running: deque[Sequence] = deque()
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        assert len(seq) < self.max_model_len
        self.waiting.append(seq)

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def schedule(self) -> tuple[list[Sequence], bool]:
        # Prefill first: admit waiting sequences in FCFS order while they fit.
        scheduled = []
        num_batched_tokens = 0
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            num_new_tokens = len(seq) - self.block_manager.num_cached_tokens(seq)
            if num_batched_tokens + num_new_tokens > self.max_num_batched_tokens:
                break
            if not self.block_manager.can_allocate(seq):
                break
            self.block_manager.allocate(seq)
            num_batched_tokens += num_new_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled.append(seq)
        if scheduled:
            return scheduled, True

        # Decode: every running sequence needs a slot for its newest token. When memory
        # runs out, evict the most recently admitted sequence; it has done the least work,
        # so recomputing it later wastes the least.
        while self.running:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self._preempt(self.running.pop())
                else:
                    self._preempt(seq)
                    break
            else:
                self.block_manager.append_slot(seq)
                scheduled.append(seq)
        self.running.extend(scheduled)
        return scheduled, False

    def _preempt(self, seq: Sequence) -> None:
        # Recompute-style: drop its KV and re-prefill prompt + generated tokens later.
        seq.status = SequenceStatus.WAITING
        self.num_preemptions += 1
        self.block_manager.free(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        for seq, token_id in zip(seqs, token_ids, strict=True):
            seq.append_token(token_id)
            params = seq.sampling_params
            if (
                (not params.ignore_eos and token_id in self.eos_token_ids)
                or seq.num_completion_tokens >= params.max_tokens
                or len(seq) >= self.max_model_len
            ):
                seq.status = SequenceStatus.FINISHED
                self.block_manager.free(seq)
                self.running.remove(seq)
