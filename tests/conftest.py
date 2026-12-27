from __future__ import annotations

from app.llm import LLMResult
import pytest


class FakeLLM:
    model_name = "fake-qwen"

    def __init__(self, responses=None, prompt_tokens=10, output_tokens=5):
        self.responses = list(responses or [])
        self.calls = []
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens

    def generate(self, messages, max_new_tokens=None):
        self.calls.append({"messages": messages, "max_new_tokens": max_new_tokens})
        text = (
            self.responses.pop(0)
            if self.responses
            else '{"answer": "нет данных", "source": null}'
        )
        return LLMResult(
            text=text,
            prompt_tokens=self.prompt_tokens,
            output_tokens=self.output_tokens,
            latency_ms=1.0,
        )


@pytest.fixture
def fake_llm_cls():
    return FakeLLM
