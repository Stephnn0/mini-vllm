from collections import deque

from minivllm.sequence import Sequence


class Block:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        # Set once the block is full: a hash of its tokens chained with every block
        # before it, so equal hashes mean equal prefixes, not just equal blocks.
        self.hash = -1
        self.token_ids: list[int] = []


class BlockManager:
    """Accounting for the paged KV cache: which physical blocks each sequence owns.

    Pure bookkeeping. The KV tensors themselves live in the model runner and are
    indexed by the block ids handed out here.

    With prefix caching, full blocks are registered by content hash and shared between
    sequences with the same prefix. A freed block keeps its hash and can still be hit
    until it is handed out again.
    """

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True):
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.blocks = [Block(i) for i in range(num_blocks)]
        # Allocate from the left, free to the right: the oldest-freed block is reused
        # (and its cached content evicted) first.
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    @staticmethod
    def compute_hash(prev_hash: int, token_ids: list[int]) -> int:
        return hash((prev_hash, tuple(token_ids)))

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # Evict whatever this block cached before.
        if self.hash_to_block.get(block.hash) == block_id:
            del self.hash_to_block[block.hash]
        block.hash = -1
        block.token_ids = []
        block.ref_count = 1
        return block_id

    def _register(self, block_id: int, block_hash: int, token_ids: list[int]) -> None:
        block = self.blocks[block_id]
        block.hash = block_hash
        block.token_ids = list(token_ids)
        self.hash_to_block[block_hash] = block_id

    def _match_prefix(self, seq: Sequence) -> list[int]:
        """Cached blocks covering the longest prefix of seq. The block holding the last
        token is never matched: at least one token must be computed to get logits."""
        if not self.enable_prefix_caching:
            return []
        hits = []
        block_hash = -1
        for i in range((len(seq) - 1) // self.block_size):
            tokens = seq.block_tokens(i, self.block_size)
            block_hash = self.compute_hash(block_hash, tokens)
            block_id = self.hash_to_block.get(block_hash)
            # Compare tokens too, so a hash collision can never serve the wrong KV.
            if block_id is None or self.blocks[block_id].token_ids != tokens:
                break
            hits.append(block_id)
        return hits

    def num_cached_tokens(self, seq: Sequence) -> int:
        return len(self._match_prefix(seq)) * self.block_size

    def can_allocate(self, seq: Sequence) -> bool:
        # Conservative: ignores hits on blocks other sequences already hold.
        return self.num_free_blocks >= seq.num_blocks_needed(self.block_size)

    def allocate(self, seq: Sequence) -> None:
        assert not seq.block_table
        hits = self._match_prefix(seq)
        for block_id in hits:
            block = self.blocks[block_id]
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
            block.ref_count += 1
            seq.block_table.append(block_id)
        seq.num_cached_tokens = len(hits) * self.block_size

        block_hash = self.blocks[hits[-1]].hash if hits else -1
        for i in range(len(hits), seq.num_blocks_needed(self.block_size)):
            tokens = seq.block_tokens(i, self.block_size)
            block_id = self._allocate_block()
            if self.enable_prefix_caching and len(tokens) == self.block_size:
                # Registered before its KV is computed. That is safe: KV is written in the
                # same step, before any sequence attends (see attention.paged_attention).
                block_hash = self.compute_hash(block_hash, tokens)
                self._register(block_id, block_hash, tokens)
            seq.block_table.append(block_id)

    def _needs_new_block(self, seq: Sequence) -> bool:
        # The newest token has no KV yet; it needs a slot at position len(seq) - 1.
        return len(seq.block_table) < seq.num_blocks_needed(self.block_size)

    def can_append(self, seq: Sequence) -> bool:
        return not self._needs_new_block(seq) or self.num_free_blocks >= 1

    def append_slot(self, seq: Sequence) -> None:
        if self._needs_new_block(seq):
            seq.block_table.append(self._allocate_block())
        assert len(seq.block_table) == seq.num_blocks_needed(self.block_size)
        # The newest token fills its block: register it, so generated text is reusable too.
        if self.enable_prefix_caching and len(seq) % self.block_size == 0:
            i = len(seq.block_table) - 1
            prev_hash = self.blocks[seq.block_table[i - 1]].hash if i > 0 else -1
            tokens = seq.block_tokens(i, self.block_size)
            self._register(seq.block_table[-1], self.compute_hash(prev_hash, tokens), tokens)

    def free(self, seq: Sequence) -> None:
        # Free tail blocks first, so a sequence's head (the part most likely to be shared,
        # e.g. a system prompt) stays in the free list, and in the cache, the longest.
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            assert block.ref_count >= 0
            if block.ref_count == 0:
                self.free_block_ids.append(block_id)
        seq.block_table = []
        seq.num_cached_tokens = 0
