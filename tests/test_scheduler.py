from minivllm.block_manager import BlockManager
from minivllm.config import EngineConfig
from minivllm.sampling_params import SamplingParams
from minivllm.scheduler import Scheduler
from minivllm.sequence import Sequence, SequenceStatus

EOS = 0


def make(num_blocks=16, block_size=4, **kwargs):
    defaults = dict(max_num_seqs=8, max_num_batched_tokens=64, max_model_len=64)
    config = EngineConfig(block_size=block_size, **{**defaults, **kwargs})
    bm = BlockManager(num_blocks, block_size)
    return Scheduler(config, bm, {EOS}), bm


def seq(n, max_tokens=100, ignore_eos=True):
    return Sequence(
        list(range(1, n + 1)), SamplingParams(max_tokens=max_tokens, ignore_eos=ignore_eos)
    )


def test_prefill_then_decode():
    sched, _ = make()
    a, b = seq(3), seq(5)
    sched.add(a)
    sched.add(b)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [a, b]
    assert a.status == b.status == SequenceStatus.RUNNING
    sched.postprocess(batch, [7, 7])
    batch, is_prefill = sched.schedule()
    assert not is_prefill and batch == [a, b]


def test_new_arrivals_prefill_before_decode():
    sched, _ = make()
    a = seq(3)
    sched.add(a)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [7])
    b = seq(3)
    sched.add(b)
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [b]
    batch, is_prefill = sched.schedule()
    assert not is_prefill and batch == [a, b]


def test_admission_respects_max_num_seqs():
    sched, _ = make(max_num_seqs=2)
    seqs = [seq(3) for _ in range(3)]
    for s in seqs:
        sched.add(s)
    batch, _ = sched.schedule()
    assert batch == seqs[:2]
    assert list(sched.waiting) == seqs[2:]


def test_admission_respects_token_budget():
    sched, _ = make(max_num_batched_tokens=10, max_model_len=10)
    a, b = seq(6), Sequence([9] * 6)
    sched.add(a)
    sched.add(b)
    batch, _ = sched.schedule()
    assert batch == [a]


def test_admission_respects_free_blocks():
    sched, _ = make(num_blocks=3)
    a, b = seq(8), seq(8)  # 2 blocks each
    sched.add(a)
    sched.add(b)
    batch, _ = sched.schedule()
    assert batch == [a]
    assert list(sched.waiting) == [b]


def test_finish_on_max_tokens_frees_blocks():
    sched, bm = make()
    a = seq(3, max_tokens=2)
    sched.add(a)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [7])
    assert a.status == SequenceStatus.RUNNING
    batch, _ = sched.schedule()
    sched.postprocess(batch, [7])
    assert a.is_finished and a.completion_token_ids == [7, 7]
    assert bm.num_free_blocks == 16
    assert sched.is_finished()


def test_finish_on_eos_unless_ignored():
    sched, _ = make()
    a, b = seq(3, ignore_eos=False), seq(3, ignore_eos=True)
    sched.add(a)
    sched.add(b)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [EOS, EOS])
    assert a.is_finished
    assert not b.is_finished


def test_finish_on_max_model_len():
    sched, _ = make(max_model_len=5, max_num_batched_tokens=5)
    a = seq(4)
    sched.add(a)
    batch, _ = sched.schedule()
    sched.postprocess(batch, [7])
    assert a.is_finished and len(a) == 5


def test_preempts_most_recent_and_readmits():
    # 3 blocks of 4 tokens. a and b take one block each; when both spill into a
    # second block only one fits, so b (admitted last) is preempted.
    sched, bm = make(num_blocks=3)
    a, b = seq(4), seq(4)
    sched.add(a)
    sched.add(b)
    sched.schedule()
    sched.postprocess([a, b], [7, 7])  # both now 5 tokens, need 2 blocks each

    batch, is_prefill = sched.schedule()
    assert not is_prefill and batch == [a]
    assert b.status == SequenceStatus.WAITING and b.block_table == []
    assert sched.num_preemptions == 1
    assert list(sched.waiting) == [b]

    sched.postprocess(batch, [7])
    a.sampling_params.max_tokens = 2
    batch, _ = sched.schedule()
    sched.postprocess(batch, [7])
    assert a.is_finished

    # b comes back as a prefill over its prompt plus the token it already generated.
    batch, is_prefill = sched.schedule()
    assert is_prefill and batch == [b]
    assert len(b) == 5 and len(b.block_table) == 2
    assert bm.num_free_blocks == 1


def test_lone_sequence_preempts_itself():
    sched, _ = make(num_blocks=1)
    a = seq(4)
    sched.add(a)
    sched.schedule()
    sched.postprocess([a], [7])  # needs a second block that doesn't exist
    batch, _ = sched.schedule()
    assert batch == []
    assert list(sched.waiting) == [a]
