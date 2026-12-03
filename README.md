# mini-vllm

A small, readable reimplementation of vLLM's core architecture: paged KV cache,
automatic prefix caching, a continuous-batching scheduler, and a model runner for
Qwen2.5-0.5B, benchmarked for throughput against Hugging Face `generate`.

```python
from minivllm import LLM, SamplingParams

llm = LLM("Qwen/Qwen2.5-0.5B-Instruct")
outputs = llm.generate(["Hello, my name is"], SamplingParams(temperature=0))
```

Status: work in progress. See [docs/design.md](docs/design.md).

## Development

```bash
pip install -e ".[dev]"
pytest -m "not gpu"
```
