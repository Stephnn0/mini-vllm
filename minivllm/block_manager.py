from collections import deque

from minivllm.sequence import Sequence


class Block:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0


class BlockManager:
    """Accounting for the paged KV cache: which physical blocks each sequence owns.

    Pure bookkeeping. The KV tensors themselves live in the model runner and are
    indexed by the block ids handed out here.
    """

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        # Allocate from the left, free to the right: the oldest-freed block is reused first.
        self.free_block_ids: deque[int] = deque(range(num_blocks))

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.ref_count = 1
        return block_id

    def num_cached_tokens(self, seq: Sequence) -> int:
        return 0

    def can_allocate(self, seq: Sequence) -> bool:
        return self.num_free_blocks >= seq.num_blocks_needed(self.block_size)

    def allocate(self, seq: Sequence) -> None:
        assert not seq.block_table
        for _ in range(seq.num_blocks_needed(self.block_size)):
            seq.block_table.append(self._allocate_block())

    def _needs_new_block(self, seq: Sequence) -> bool:
        # The newest token has no KV yet; it needs a slot at position len(seq) - 1.
        return len(seq.block_table) < seq.num_blocks_needed(self.block_size)

    def can_append(self, seq: Sequence) -> bool:
        return not self._needs_new_block(seq) or self.num_free_blocks >= 1

    def append_slot(self, seq: Sequence) -> None:
        if self._needs_new_block(seq):
            seq.block_table.append(self._allocate_block())
        assert len(seq.block_table) == seq.num_blocks_needed(self.block_size)

    def free(self, seq: Sequence) -> None:
        # Free tail blocks first, so the head of a sequence (the part most likely to be
        # shared once prefix caching exists) stays in the free list longest.
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            assert block.ref_count >= 0
            if block.ref_count == 0:
                self.free_block_ids.append(block_id)
        seq.block_table = []
        seq.num_cached_tokens = 0
