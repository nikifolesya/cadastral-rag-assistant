from __future__ import annotations

import time
from typing import Optional

from app.config import Settings
from app.guards import detect_prompt_injection
from app.prompts import REFUSAL, build_rag_messages, build_verifier_messages
from app.schemas import AskResponse, SourceChunk
from app.storage import SQLiteStorage
from app.verification import is_refusal, parse_response, same_answer


class RAGPipeline:
    """Оркестратор ответа: guard → retrieval → LLM → второй проход проверки."""

    def __init__(self, settings: Settings, embedder, store, llm, storage: Optional[SQLiteStorage] = None):
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.storage = storage
        self.model_name = getattr(llm, "model_name", settings.llm_model)

    def retrieve(self, question: str, k: Optional[int] = None) -> list[dict]:
        """Находит top-k ближайших фрагментов корпуса по косинусной близости."""
        top_k = k or self.settings.top_k
        vector = self.embedder.encode([question], prefix="query: ")[0]
        return self.store.search(vector, top_k)

    def ask(self, question: str, verify: Optional[bool] = None,
            log: bool = True) -> AskResponse:
        """Отвечает на вопрос, при необходимости выполняя второй проход проверки."""
        started = time.perf_counter()
        verify_enabled = (
            self.settings.verifier_enabled if verify is None else bool(verify)
        )
        injection = (
            detect_prompt_injection(question)
            if self.settings.guard_enabled else None
        )
        if injection is not None:
            response = AskResponse(
                question=question,
                answer=None,
                verified_answer=None,
                verdict="",
                sources=[],
                raw="",
                verified_raw="",
                guard_triggered=True,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                prompt_tokens=0,
                output_tokens=0,
                llm_model=self.model_name,
            )
            self._log(question, response, refusal=True)
            return response

        sources = self.retrieve(question)
        messages = build_rag_messages(question, sources)
        first = self.llm.generate(messages, self.settings.max_new_tokens)
        answer, source = parse_response(first.text)

        prompt_tokens = first.prompt_tokens
        output_tokens = first.output_tokens
        verified_answer = answer
        verdict = ""
        raw_verifier = ""

        if verify_enabled and answer is not None and not is_refusal(answer):
            if source is None or not (1 <= source <= len(sources)):
                verdict = "нет"
                verified_answer = REFUSAL
            else:
                chosen = sources[source - 1]
                verifier_messages = build_verifier_messages(question, chosen)
                second = self.llm.generate(
                    verifier_messages, self.settings.max_new_tokens,
                )
                raw_verifier = second.text
                prompt_tokens += second.prompt_tokens
                output_tokens += second.output_tokens
                second_answer, _ = parse_response(second.text)
                agreed = (
                    second_answer is not None
                    and not is_refusal(second_answer)
                    and same_answer(answer, second_answer)
                )
                verdict = "да" if agreed else "нет"
                verified_answer = answer if agreed else REFUSAL

        response = AskResponse(
            question=question,
            answer=answer,
            verified_answer=verified_answer,
            source=source,
            verdict=verdict,
            sources=[SourceChunk(**source_item) for source_item in sources],
            raw=first.text,
            verified_raw=raw_verifier,
            guard_triggered=False,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            llm_model=self.model_name,
        )
        self._log(question, response, refusal=is_refusal(answer))
        return response

    def _log(self, question: str, response: AskResponse, refusal: bool) -> None:
        if self.storage is None:
            return
        request_id = self.storage.save_request(
            question=question,
            raw_first=response.raw,
            answer=response.answer,
            source=response.source,
            verdict=response.verdict,
            verified_answer=response.verified_answer,
            raw_verifier=response.verified_raw,
            guard_triggered=response.guard_triggered,
            refusal=refusal,
            prompt_tokens=response.prompt_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
            llm_model=response.llm_model,
            sources=[source.model_dump() for source in response.sources],
        )
        response.request_id = request_id
