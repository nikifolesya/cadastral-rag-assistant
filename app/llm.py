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


class LlamaServerLLM:
    """Клиент локального llama-server с GGUF-моделью Qwen3-4B (Q4_K_M)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B-GGUF:Q4_K_M",
        server_url: str = "http://127.0.0.1:8080",
        tokenizer_model: str = "Qwen/Qwen3-4B",
        max_new_tokens: int = 64,
        timeout: float = 120.0,
        wait_timeout: float = 300.0,
    ):
        from transformers import AutoTokenizer
        import requests

        self.model_name = model_name
        self.server_url = server_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        self.requests = requests
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)
        self.wait_ready(wait_timeout)

    def wait_ready(self, timeout: float = 300.0) -> None:
        started = time.perf_counter()
        while time.perf_counter() - started < timeout:
            try:
                response = self.requests.get(
                    f"{self.server_url}/health", timeout=2,
                )
                if response.status_code == 200:
                    return
            except self.requests.RequestException:
                pass
            time.sleep(1.0)
        raise RuntimeError(
            f"llama-server недоступен по адресу {self.server_url} "
            f"в течение {timeout:.0f} с"
        )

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
        prompt = self.render_prompt(messages)
        prompt_tokens = len(
            self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
        limit = max_new_tokens or self.max_new_tokens
        payload = {
            "prompt": prompt,
            "n_predict": int(limit),
            "temperature": 0,
            "stream": False,
            "cache_prompt": False,
        }
        started = time.perf_counter()
        response = self.requests.post(
            f"{self.server_url}/completion",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        latency_ms = (time.perf_counter() - started) * 1000.0
        data = response.json()
        text = (data.get("content") or "").strip()
        output_tokens = int(data.get("tokens_predicted", 0))
        if output_tokens <= 0 and text:
            output_tokens = len(
                self.tokenizer(text, add_special_tokens=False)["input_ids"]
            )
        return LLMResult(
            text=text,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )


class TransformersLLM:
    """Локальная чат-модель через transformers (резервный/отладочный backend)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B",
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
