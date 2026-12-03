import pytest

from minivllm import EngineConfig, SamplingParams
from minivllm.sequence import Sequence, SequenceStatus


def test_sampling_params_defaults():
    p = SamplingParams()
    assert p.temperature == 1.0 and p.top_p == 1.0 and p.max_tokens == 128


def test_sampling_params_rejects_bad_values():
    with pytest.raises(AssertionError):
        SamplingParams(top_p=0)
    with pytest.raises(AssertionError):
        SamplingParams(temperature=-1)


def test_engine_config_defaults():
    c = EngineConfig()
    assert c.block_size == 16 and c.enable_prefix_caching


def test_sequence_basics():
    seq = Sequence([1, 2, 3, 4, 5])
    assert len(seq) == 5
    assert seq.status == SequenceStatus.WAITING
    assert seq.last_token == 5
    assert seq.num_blocks_needed(4) == 2
    assert seq.block_tokens(1, 4) == [5]
    seq.append_token(9)
    assert seq.completion_token_ids == [9]
    assert seq.num_completion_tokens == 1


def test_sequence_ids_are_unique():
    assert Sequence([1]).seq_id != Sequence([1]).seq_id
