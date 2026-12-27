from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Protocol


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class LLMBackend(Protocol):
    model_name: str

    def generate(self, messages: List[dict], max_new_tokens: Optional[int] = None) -> LLMResult:
        ...


class TransformersLLM:
    """Локальная чат-модель Qwen3 через transformers (CPU по умолчанию)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        device: str = "cpu",
        max_new_tokens: int = 64,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch as _torch

        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=_torch.float32,
        ).to(device).eval()

    def render_prompt(self, messages: List[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def count_prompt_tokens(self, messages: List[dict]) -> int:
        prompt = self.render_prompt(messages)
        return len(
            self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )

    def generate(self, messages: List[dict], max_new_tokens: Optional[int] = None) -> LLMResult:
        import torch

        prompt = self.render_prompt(messages)
        inputs = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt",
        ).to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        limit = max_new_tokens or self.max_new_tokens
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        new_ids = output[0, prompt_tokens:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return LLMResult(
            text=text,
            prompt_tokens=prompt_tokens,
            output_tokens=int(new_ids.shape[0]),
            latency_ms=latency_ms,
        )
