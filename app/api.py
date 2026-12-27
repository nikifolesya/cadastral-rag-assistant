from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings
from app.llm import LlamaServerLLM, TransformersLLM
from app.embeddings import E5Embedder
from app.indexing import ensure_index
from app.rag import RAGPipeline
from app.schemas import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsResponse,
)
from app.storage import SQLiteStorage
from app.vector_store import QdrantVectorStore


def build_default_pipeline(settings: Settings):
    """Создает реальные компоненты: e5, Qdrant, llama-server/Qwen3 и SQLite."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    embedder = E5Embedder(settings.embedding_model, device=settings.device)
    store = QdrantVectorStore(
        settings.qdrant_path, collection=settings.qdrant_collection,
    )
    ensure_index(settings, embedder, store)
    if settings.llm_backend == "transformers":
        llm = TransformersLLM(
            settings.llm_tokenizer_model,
            device=settings.device,
            max_new_tokens=settings.max_new_tokens,
        )
    else:
        llm = LlamaServerLLM(
            model_name=settings.llm_model,
            server_url=settings.llm_server_url,
            tokenizer_model=settings.llm_tokenizer_model,
            max_new_tokens=settings.max_new_tokens,
            timeout=120.0,
            wait_timeout=300.0,
        )
    storage = SQLiteStorage(settings.db_path)
    pipeline = RAGPipeline(settings, embedder, store, llm, storage)
    return pipeline, storage


def create_app(
    settings: Optional[Settings] = None,
    pipeline: Optional[RAGPipeline] = None,
    storage: Optional[SQLiteStorage] = None,
) -> FastAPI:
    """Создаёт FastAPI-приложение; для тестов можно передать готовые компоненты."""
    current_settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if getattr(application.state, "pipeline", None) is None:
            pipeline_obj, storage_obj = build_default_pipeline(current_settings)
            application.state.pipeline = pipeline_obj
            application.state.storage = storage_obj
        yield

    application = FastAPI(
        title="cadastral-rag-assistant",
        description="RAG-ассистент по кадастровым документам с проверкой ответов",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.settings = current_settings
    if pipeline is not None:
        application.state.pipeline = pipeline
    if storage is not None:
        application.state.storage = storage

    @application.get("/health", response_model=HealthResponse)
    def health():
        pipe = application.state.pipeline
        store = getattr(pipe, "store", None)
        chunks = store.count() if store is not None else 0
        return HealthResponse(
            status="ok",
            llm_model=current_settings.llm_model,
            embedding_model=current_settings.embedding_model,
            chunks=int(chunks),
            verifier_enabled=current_settings.verifier_enabled,
            llm_backend=current_settings.llm_backend,
            top_k=current_settings.top_k,
            max_new_tokens=current_settings.max_new_tokens,
            guard_enabled=current_settings.guard_enabled,
        )

    @application.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest):
        pipe = application.state.pipeline
        return pipe.ask(request.question, verify=request.verify)

    @application.get("/metrics", response_model=MetricsResponse)
    def metrics():
        storage_obj = application.state.storage
        return MetricsResponse(**storage_obj.service_metrics())

    @application.get("/requests")
    def requests(limit: int = Query(default=20, ge=1, le=200)):
        return {"requests": application.state.storage.list_requests(limit=limit)}

    @application.post("/feedback", response_model=FeedbackResponse)
    def feedback(request: FeedbackRequest):
        storage_obj = application.state.storage
        if storage_obj.get_request(request.request_id) is None:
            raise HTTPException(status_code=404, detail="Запрос не найден")
        feedback_id = storage_obj.add_feedback(
            request.request_id, request.rating, request.comment,
        )
        return FeedbackResponse(id=feedback_id)

    return application


app = create_app()
