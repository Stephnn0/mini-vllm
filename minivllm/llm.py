from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, GenerationConfig

from minivllm.block_manager import BlockManager
from minivllm.config import EngineConfig
from minivllm.model_runner import ModelRunner
from minivllm.sampler import sample
from minivllm.sampling_params import SamplingParams
from minivllm.scheduler import Scheduler
from minivllm.sequence import Sequence


@dataclass
class RequestOutput:
    prompt: str | list[int]
    text: str
    token_ids: list[int]


class LLM:
    def __init__(self, model: str, **kwargs):
        self.config = EngineConfig(model=model, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model_runner = ModelRunner(self.config)
        num_blocks = self.model_runner.num_kv_blocks
        # A single max-length sequence must always fit, or preemption could loop forever.
        assert num_blocks * self.config.block_size >= self.config.max_model_len
        self.block_manager = BlockManager(
            num_blocks, self.config.block_size, self.config.enable_prefix_caching
        )
        self.scheduler = Scheduler(self.config, self.block_manager, self._eos_token_ids(model))
        self.generators: dict[int, torch.Generator] = {}
        self.num_prompt_tokens = 0
        self.num_cached_tokens = 0

    def _eos_token_ids(self, model: str) -> set[int]:
        # Instruct models often stop on several tokens (e.g. <|im_end|> and <|endoftext|>).
        eos = GenerationConfig.from_pretrained(model).eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        return set(eos) if isinstance(eos, list) else {eos}

    @property
    def prefix_cache_hit_rate(self) -> float:
        return self.num_cached_tokens / max(1, self.num_prompt_tokens)

    def add_request(self, prompt: str | list[int], params: SamplingParams) -> Sequence:
        token_ids = self.tokenizer(prompt).input_ids if isinstance(prompt, str) else prompt
        seq = Sequence(token_ids, params)
        if params.seed is not None:
            gen = torch.Generator(self.model_runner.device)
            self.generators[seq.seq_id] = gen.manual_seed(params.seed)
        self.scheduler.add(seq)
        return seq

    def step(self) -> list[Sequence]:
        """Run one engine iteration; return the sequences that finished in it."""
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            return []
        if is_prefill:
            self.num_prompt_tokens += sum(len(seq) for seq in seqs)
            self.num_cached_tokens += sum(seq.num_cached_tokens for seq in seqs)
        logits = self.model_runner.run(seqs, is_prefill)
        generators = [self.generators.get(seq.seq_id) for seq in seqs]
        token_ids = sample(logits, [seq.sampling_params for seq in seqs], generators)
        self.scheduler.postprocess(seqs, token_ids)
        finished = [seq for seq in seqs if seq.is_finished]
        for seq in finished:
            self.generators.pop(seq.seq_id, None)
        return finished

    def generate(
        self,
        prompts: str | list[str] | list[list[int]],
        params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[RequestOutput]:
        if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
            prompts = [prompts]
        if not isinstance(params, list):
            params = [params or SamplingParams()] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params, strict=True)]
        while not self.scheduler.is_finished():
            self.step()
        return [
            RequestOutput(
                prompt=prompt,
                text=self.tokenizer.decode(seq.completion_token_ids, skip_special_tokens=True),
                token_ids=seq.completion_token_ids,
            )
            for prompt, seq in zip(prompts, seqs)
        ]
