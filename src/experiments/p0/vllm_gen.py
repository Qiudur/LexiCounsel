"""Thin wrapper around vLLM offline inference for Qwen3 in non-thinking mode."""
from __future__ import annotations

from typing import List, Optional

from .common import strip_think


class Generator:
    def __init__(self, model: str, lora: Optional[str] = None, max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.88, tp: int = 1):
        from vllm import LLM
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(model=model, enable_lora=bool(lora), max_lora_rank=64, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tp, seed=42)
        self.lora = None
        if lora:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("adapter", 1, lora)

    def template(self, prompt: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def __call__(self, prompts: List[str], temperature: float = 0.0, top_p: float = 1.0,
                 max_tokens: int = 512, n: int = 1, seed: int = 42) -> List[List[str]]:
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                            max_tokens=max_tokens, n=n, seed=seed)
        outs = self.llm.generate([self.template(p) for p in prompts], sp, lora_request=self.lora)
        return [[strip_think(o.text) for o in out.outputs] for out in outs]
