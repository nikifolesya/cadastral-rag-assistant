from __future__ import annotations

from app.llm import LlamaServerLLM


class DummyResponse:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "content": '{"answer": "1024", "source": 1}',
            "tokens_predicted": 9,
        }


class DummyRequests:
    class RequestException(Exception):
        pass

    def __init__(self):
        self.post_calls = []

    def get(self, url, timeout=2):
        return DummyResponse()

    def post(self, url, json=None, timeout=None):
        self.post_calls.append({"url": url, "json": json, "timeout": timeout})
        return DummyResponse()


class DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False
        return "PROMPT TEXT"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1, 2, 3]}


def test_llama_server_llm_payload_and_result(monkeypatch):
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda name: DummyTokenizer()),
    )
    dummy_requests = DummyRequests()

    import requests
    monkeypatch.setattr(requests, "get", dummy_requests.get)
    monkeypatch.setattr(requests, "post", dummy_requests.post)

    llm = LlamaServerLLM(
        model_name="Qwen/Qwen3-4B-GGUF:Q4_K_M",
        server_url="http://127.0.0.1:8080",
        tokenizer_model="Qwen/Qwen3-4B",
        max_new_tokens=32,
        wait_timeout=1.0,
    )
    result = llm.generate(
        [{"role": "user", "content": "вопрос"}], max_new_tokens=16,
    )
    assert result.text == '{"answer": "1024", "source": 1}'
    assert result.prompt_tokens == 3
    assert result.output_tokens == 9
    assert result.latency_ms >= 0
    call = dummy_requests.post_calls[0]
    assert call["url"] == "http://127.0.0.1:8080/completion"
    assert call["json"]["prompt"] == "PROMPT TEXT"
    assert call["json"]["n_predict"] == 16
    assert call["json"]["temperature"] == 0
    assert call["json"]["stream"] is False
    assert call["json"]["cache_prompt"] is False
