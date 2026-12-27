from __future__ import annotations

import json
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

SAMPLE_QUESTIONS = [
    "Какой формат у кадастрового номера земельного участка?",
    "Какой IoU считается хорошим совпадением границ?",
    "Что такое сервитут и как он регистрируется?",
    "Какие ограничения действуют в водоохранной зоне реки длиной 60 км?",
    "Какой телефон службы поддержки сервиса?",
]


def api_get(path: str, timeout: float = 10.0):
    return requests.get(f"{API_URL}{path}", timeout=timeout)


def api_post(path: str, payload: dict, timeout: float = 180.0):
    return requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)


def check_api():
    try:
        response = api_get("/health", timeout=3.0)
        if response.ok:
            return response.json()
    except requests.RequestException:
        return None
    return None


st.set_page_config(
    page_title="Кадастровый RAG-ассистент",
    page_icon="🗺️",
    layout="wide",
)

st.title("Кадастровый RAG-ассистент")
st.caption(
    "Ответы по документам корпуса с указанием источника и вторым проходом проверки"
)

health = check_api()
with st.sidebar:
    st.header("Сервис")
    if health:
        st.success("API доступен")
        st.write(f"Модель: `{health['llm_model']}`")
        st.write(f"Эмбеддинги: `{health['embedding_model']}`")
        st.write(f"Фрагментов в индексе: {health['chunks']}")
        st.write(
            "Проверка ответов: "
            + ("включена" if health["verifier_enabled"] else "выключена")
        )
    else:
        st.error(f"API недоступен: {API_URL}")
        st.caption("Запустите `make run` или `docker compose up --build`")

    st.header("Примеры вопросов")
    for index, sample in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample, key=f"sample_{index}", use_container_width=True):
            st.session_state["question_box"] = sample

if "messages" not in st.session_state:
    st.session_state["messages"] = []

tab_chat, tab_metrics, tab_history = st.tabs(
    ["Чат", "Метрики сервиса", "История запросов"]
)

with tab_chat:
    question = st.text_area(
        "Ваш вопрос по кадастровым документам",
        key="question_box",
        height=90,
        placeholder="Например: какой порог IoU считается хорошим?",
    )
    if st.button("Спросить", type="primary", disabled=not question.strip()):
        if health is None:
            st.error("API недоступен, сначала запустите сервис.")
        else:
            with st.spinner("Ищу фрагменты и проверяю ответ..."):
                try:
                    response = api_post("/ask", {"question": question.strip()})
                    response.raise_for_status()
                    result = response.json()
                except requests.RequestException as error:
                    st.error(f"Ошибка обращения к API: {error}")
                    result = None
            if result is not None:
                st.session_state["messages"].insert(0, result)
                if result.get("guard_triggered"):
                    st.warning(
                        "Запрос отклонён защитным контуром: обнаружена попытка "
                        "инъекции промпта."
                    )
                else:
                    verdict = result.get("verdict") or "не проверялся"
                    answer = result.get("verified_answer")
                    if answer is None:
                        answer = result.get("answer")
                    st.subheader("Ответ")
                    st.write(answer if answer is not None else "— не разобран —")
                    cols = st.columns(4)
                    cols[0].metric("Вердикт проверки", verdict)
                    cols[1].metric("Источник", result.get("source") or "—")
                    cols[2].metric("Время, мс", result.get("latency_ms", 0))
                    cols[3].metric(
                        "Токены",
                        f"{result.get('prompt_tokens', 0)} / {result.get('output_tokens', 0)}",
                    )
                    if result.get("raw"):
                        with st.expander("Сырой ответ модели (первый проход)"):
                            st.code(result["raw"], language="json")
                    if result.get("verified_raw"):
                        with st.expander("Сырой ответ проверяющего прохода"):
                            st.code(result["verified_raw"], language="json")
                    with st.expander(
                        f"Найденные фрагменты ({len(result.get('sources', []))})"
                    ):
                        for index, source in enumerate(
                            result.get("sources", []), 1
                        ):
                            st.markdown(
                                f"**{index}. {source.get('doc')} — "
                                f"{source.get('heading') or 'без заголовка'}** "
                                f"(score={source.get('score')})"
                            )
                            st.write(source.get("text", ""))
                    if result.get("request_id"):
                        fb_cols = st.columns([1, 1, 6])
                        if fb_cols[0].button(
                            "👍", key=f"up_{result['request_id']}"
                        ):
                            api_post(
                                "/feedback",
                                {
                                    "request_id": result["request_id"],
                                    "rating": 1,
                                    "comment": "полезно",
                                },
                            )
                            st.toast("Спасибо за оценку")
                        if fb_cols[1].button(
                            "👎", key=f"down_{result['request_id']}"
                        ):
                            api_post(
                                "/feedback",
                                {
                                    "request_id": result["request_id"],
                                    "rating": -1,
                                    "comment": "не помогло",
                                },
                            )
                            st.toast("Спасибо, оценка учтена")

    if st.session_state["messages"]:
        st.divider()
        st.caption("Последние ответы в этой сессии")
        for result in st.session_state["messages"][1:6]:
            st.markdown(
                f"**Вопрос:** {result['question']}  \n"
                f"**Ответ:** {result.get('verified_answer') or result.get('answer')}"
            )

with tab_metrics:
    if health is None:
        st.info("API недоступен, метрики не загружены.")
    else:
        try:
            metrics = api_get("/metrics").json()
        except requests.RequestException as error:
            st.error(f"Не удалось получить метрики: {error}")
            metrics = None
        if metrics:
            row = st.columns(4)
            row[0].metric("Запросов", metrics["total_requests"])
            row[1].metric("Среднее время, мс", metrics["avg_latency_ms"])
            row[2].metric("p95, мс", metrics["p95_latency_ms"])
            row[3].metric("Доля отказов", metrics["refusal_rate"])
            row2 = st.columns(4)
            row2[0].metric("Токенов промпта", metrics["total_prompt_tokens"])
            row2[1].metric("Токенов ответа", metrics["total_output_tokens"])
            row2[2].metric("Средний промпт", metrics["avg_prompt_tokens"])
            row2[3].metric("Проверено", metrics["verified_share"])
            st.caption(
                "Метрики считаются по журналу SQLite без эталонных ответов."
            )

with tab_history:
    if health is None:
        st.info("API недоступен, история не загружена.")
    else:
        try:
            requests_data = api_get("/requests?limit=20").json()["requests"]
        except requests.RequestException as error:
            st.error(f"Не удалось получить историю: {error}")
            requests_data = []
        if requests_data:
            st.dataframe(requests_data, use_container_width=True)
        else:
            st.info("Запросов пока нет.")
