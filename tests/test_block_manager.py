from collections import Counter

from minivllm.block_manager import BlockManager
from minivllm.sequence import Sequence

BLOCK_SIZE = 4


def check_invariants(bm: BlockManager, seqs: list[Sequence]) -> None:
    owners = Counter(b for seq in seqs for b in seq.block_table)
    free = set(bm.free_block_ids)
    assert len(free) == len(bm.free_block_ids), "block freed twice"
    for block in bm.blocks:
        assert block.ref_count == owners[block.block_id]
        assert (block.block_id in free) == (block.ref_count == 0)


def test_allocate_assigns_enough_blocks():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE)
    seq = Sequence(list(range(9)))  # 9 tokens -> 3 blocks
    assert bm.can_allocate(seq)
    bm.allocate(seq)
    assert len(seq.block_table) == 3
    assert len(set(seq.block_table)) == 3
    assert bm.num_free_blocks == 7
    check_invariants(bm, [seq])


def test_can_allocate_false_when_out_of_blocks():
    bm = BlockManager(num_blocks=2, block_size=BLOCK_SIZE)
    assert not bm.can_allocate(Sequence(list(range(9))))
    assert bm.can_allocate(Sequence(list(range(8))))


def test_free_returns_blocks():
    bm = BlockManager(num_blocks=4, block_size=BLOCK_SIZE)
    a, b = Sequence(list(range(5))), Sequence(list(range(3)))
    bm.allocate(a)
    bm.allocate(b)
    check_invariants(bm, [a, b])
    bm.free(a)
    assert a.block_table == []
    assert bm.num_free_blocks == 3
    check_invariants(bm, [b])
    bm.free(b)
    assert bm.num_free_blocks == 4
    check_invariants(bm, [])


def test_append_slot_only_allocates_at_block_boundary():
    bm = BlockManager(num_blocks=4, block_size=BLOCK_SIZE)
    seq = Sequence(list(range(3)))
    bm.allocate(seq)
    assert len(seq.block_table) == 1

    seq.append_token(100)  # 4 tokens: still fits in block 0
    bm.append_slot(seq)
    assert len(seq.block_table) == 1

    seq.append_token(101)  # 5 tokens: spills into a new block
    assert bm.can_append(seq)
    bm.append_slot(seq)
    assert len(seq.block_table) == 2
    check_invariants(bm, [seq])


def test_can_append_false_when_full():
    bm = BlockManager(num_blocks=1, block_size=BLOCK_SIZE)
    seq = Sequence(list(range(4)))
    bm.allocate(seq)
    seq.append_token(100)
    assert not bm.can_append(seq)


def test_freed_blocks_reused_oldest_first():
    bm = BlockManager(num_blocks=3, block_size=BLOCK_SIZE)
    a, b = Sequence([1]), Sequence([2])
    bm.allocate(a)
    bm.allocate(b)
    bm.free(a)
    bm.free(b)
    # Free list is now [2, 0, 1]: the never-used block, then a's, then b's.
    c, d, e = Sequence([3]), Sequence([4]), Sequence([5])
    for s in (c, d, e):
        bm.allocate(s)
    assert c.block_table == [2]
    assert d.block_table == [0]
    assert e.block_table == [1]


def test_free_releases_tail_blocks_first():
    bm = BlockManager(num_blocks=3, block_size=BLOCK_SIZE)
    seq = Sequence(list(range(12)))
    bm.allocate(seq)
    assert seq.block_table == [0, 1, 2]
    bm.free(seq)
    assert list(bm.free_block_ids) == [2, 1, 0]


# Prefix caching


def test_shared_prefix_reuses_blocks():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE)
    prefix = list(range(100, 108))  # two full blocks
    a = Sequence(prefix + [1, 2])
    b = Sequence(prefix + [3])
    bm.allocate(a)
    assert bm.num_cached_tokens(b) == 8
    bm.allocate(b)
    assert b.block_table[:2] == a.block_table[:2]
    assert b.block_table[2] != a.block_table[2]
    assert b.num_cached_tokens == 8
    assert bm.blocks[a.block_table[0]].ref_count == 2
    check_invariants(bm, [a, b])


def test_partial_last_block_is_never_shared():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE)
    a = Sequence([1, 2, 3, 4, 5, 6])
    b = Sequence([1, 2, 3, 4, 5, 6])
    bm.allocate(a)
    bm.allocate(b)
    assert b.block_table[0] == a.block_table[0]
    assert b.block_table[1] != a.block_table[1]
    check_invariants(bm, [a, b])


def test_fully_cached_prompt_recomputes_last_block():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE)
    tokens = list(range(8))
    a, b = Sequence(tokens), Sequence(tokens)
    bm.allocate(a)
    bm.allocate(b)
    assert b.num_cached_tokens == 4
    assert b.block_table[0] == a.block_table[0]
    assert b.block_table[1] != a.block_table[1]


def test_divergence_stops_reuse():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE)
    a = Sequence([1, 2, 3, 4, 5, 6, 7, 8, 9])
    b = Sequence([0, 2, 3, 4, 5, 6, 7, 8, 9])  # same second block, different first
    bm.allocate(a)
    bm.allocate(b)
    assert b.num_cached_tokens == 0
    assert not set(a.block_table) & set(b.block_table)


def test_freed_block_still_hits_until_reallocated():
    bm = BlockManager(num_blocks=4, block_size=BLOCK_SIZE)
    a = Sequence([1, 2, 3, 4, 5])
    bm.allocate(a)
    cached_block = a.block_table[0]
    bm.free(a)
    b = Sequence([1, 2, 3, 4, 9])
    bm.allocate(b)
    assert b.block_table[0] == cached_block
    assert b.num_cached_tokens == 4
    check_invariants(bm, [b])


def test_reallocated_block_drops_old_hash():
    bm = BlockManager(num_blocks=2, block_size=BLOCK_SIZE)
    a = Sequence([1, 2, 3, 4, 5])
    bm.allocate(a)
    bm.free(a)
    # Uses both blocks, overwriting a's cached block.
    filler = Sequence([9, 9, 9, 9, 9])
    bm.allocate(filler)
    bm.free(filler)
    assert bm.num_cached_tokens(Sequence([1, 2, 3, 4, 5])) == 0


def test_decode_registers_filled_block():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE)
    a = Sequence([1, 2, 3])
    bm.allocate(a)
    a.append_token(4)  # fills block 0 during decode
    bm.append_slot(a)
    b = Sequence([1, 2, 3, 4, 5])
    bm.allocate(b)
    assert b.num_cached_tokens == 4
    assert b.block_table[0] == a.block_table[0]


def test_prefix_caching_disabled():
    bm = BlockManager(num_blocks=10, block_size=BLOCK_SIZE, enable_prefix_caching=False)
    a, b = Sequence(list(range(9))), Sequence(list(range(9)))
    bm.allocate(a)
    bm.allocate(b)
    assert b.num_cached_tokens == 0
    assert not set(a.block_table) & set(b.block_table)


def test_scheduler_budget_counts_only_uncached_tokens():
    from minivllm.config import EngineConfig
    from minivllm.scheduler import Scheduler

    config = EngineConfig(block_size=4, max_num_batched_tokens=12, max_model_len=12)
    bm = BlockManager(num_blocks=20, block_size=4)
    sched = Scheduler(config, bm, set())
    prefix = list(range(100, 108))
    a, b = Sequence(prefix + [1]), Sequence(prefix + [2])
    sched.add(a)
    sched.add(b)
    # a costs 9 tokens; b would cost 9 too without caching, but only 1 with it.
    batch, _ = sched.schedule()
    assert batch == [a, b]
