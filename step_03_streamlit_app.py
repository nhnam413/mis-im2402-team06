from __future__ import annotations

"""Giao diện web Streamlit cho chatbot Jollibee."""

from pathlib import Path

import streamlit as st

from src.step_02_chatbot import (
    ChatService,
    KnowledgeRecord,
    OllamaClient,
    Retriever,
    get_settings,
    load_records,
)

st.set_page_config(
    page_title="Jollibee tư vấn",
    page_icon=":material/fastfood:",
    layout="centered",
    initial_sidebar_state="expanded",
)

SUGGESTIONS = {
    ":material/restaurant: Gợi ý món dưới 100.000đ": "Gợi ý cho mình một phần ăn dưới 100.000 đồng.",
    ":material/storefront: Tìm cửa hàng": "Cho mình tìm cửa hàng Jollibee và giờ mở cửa.",
    ":material/celebration: Tiệc sinh nhật": "Jollibee có dịch vụ tổ chức tiệc sinh nhật không?",
    ":material/local_offer: Khuyến mãi": "Jollibee hiện có thông tin khuyến mãi nào?",
}


@st.cache_resource(show_spinner=False)
def load_retriever(path_text: str, modified_ns: int) -> Retriever:
    del modified_ns
    return Retriever(load_records(Path(path_text)))


@st.cache_data(ttl=20, max_entries=4, show_spinner=False)
def ollama_status(base_url: str, chat_model: str, embed_model: str) -> tuple[bool, str]:
    return OllamaClient(base_url, chat_model, embed_model).health()


def render_sources(sources: list[dict[str, object]] | list[KnowledgeRecord]) -> None:
    if not sources:
        return
    with st.expander("Nguồn tham khảo"):
        seen: set[str] = set()
        for source in sources:
            if isinstance(source, KnowledgeRecord):
                title, url, updated = source.title, source.source_url, source.updated_at
            else:
                title = str(source.get("title", "Nguồn"))
                url = str(source.get("source_url", ""))
                updated = str(source.get("updated_at", ""))
            if not url or url in seen:
                continue
            seen.add(url)
            if url.startswith("http"):
                st.markdown(
                    f"- [{title}]({url})"
                    + (f" — cập nhật {updated}" if updated else "")
                )
            else:
                st.markdown(f"- {title} — dữ liệu Excel ban đầu")


settings = get_settings()
st.session_state.setdefault("messages", [])

knowledge_exists = settings.knowledge_file.exists()
modified_ns = settings.knowledge_file.stat().st_mtime_ns if knowledge_exists else 0
retriever = load_retriever(str(settings.knowledge_file), modified_ns)
client = OllamaClient(
    settings.ollama_base_url, settings.chat_model, settings.embed_model
)
service = ChatService(retriever, client, settings.top_k)

with st.sidebar:
    st.header("Trạng thái")
    st.metric("Tài liệu", f"{len(retriever.records):,}", border=True)
    healthy, version = ollama_status(
        settings.ollama_base_url, settings.chat_model, settings.embed_model
    )
    if healthy:
        st.success(f"Ollama {version}", title="Model local đã sẵn sàng")
    else:
        st.warning(
            "Chatbot vẫn tìm kiếm được dữ liệu, nhưng câu trả lời sẽ ở chế độ dự phòng.",
            title="Chưa kết nối Ollama",
        )
    st.caption(f"Chat model: `{settings.chat_model}`")
    st.caption(f"Embedding: `{settings.embed_model}`")
    if st.button("Xóa hội thoại", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.link_button(
        "Đặt món trên kênh chính thức",
        settings.order_url,
        icon=":material/open_in_new:",
        width="stretch",
    )
    st.caption("Đồ án thử nghiệm, không phải kênh chăm sóc khách hàng chính thức.")

st.title("Jollibee tư vấn")
st.caption("Hỏi về món ăn, giá, cửa hàng, khuyến mãi và dịch vụ Jollibee Việt Nam.")

if not knowledge_exists:
    st.error(
        "Chạy `python -m src.step_01_ingest` để tạo `data/knowledge_base.jsonl` trước khi sử dụng.",
        title="Chưa có dữ liệu",
    )
    st.stop()

if not st.session_state.messages:
    with st.chat_message("assistant", avatar=":material/fastfood:"):
        st.markdown(
            "Xin chào! Mình có thể giúp bạn xem menu, tham khảo giá, tìm cửa hàng "
            "hoặc tìm hiểu dịch vụ của Jollibee."
        )

for message in st.session_state.messages:
    avatar = ":material/fastfood:" if message["role"] == "assistant" else None
    with st.chat_message(str(message["role"]), avatar=avatar):
        st.markdown(str(message["content"]))
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

prompt = st.chat_input(
    "Bạn muốn hỏi gì về Jollibee?",
    key="chat_prompt",
    max_chars=1000,
    submit_mode="disable",
)

if not st.session_state.messages:
    suggestion_slot = st.empty()
    selected = suggestion_slot.pills(
        "Câu hỏi gợi ý",
        list(SUGGESTIONS),
        selection_mode="single",
        label_visibility="collapsed",
        key="suggested_question",
        wrap=True,
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestion_slot.empty()

if prompt:
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/fastfood:"):
        with st.status(
            ":shimmer[Đang tìm thông tin phù hợp]", type="compact"
        ) as status:
            answer = service.respond(prompt, prior_history)
            status.update(label=answer.retrieval_mode, state="complete")
        st.markdown(answer.text)
        render_sources(answer.sources)
        if not answer.used_model:
            st.caption("Đang dùng chế độ dự phòng vì model local chưa phản hồi.")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.text,
            "sources": [
                {
                    "title": source.title,
                    "source_url": source.source_url,
                    "updated_at": source.updated_at,
                }
                for source in answer.sources
            ],
        }
    )
