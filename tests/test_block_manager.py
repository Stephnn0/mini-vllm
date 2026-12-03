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
