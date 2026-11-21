from __future__ import annotations

"""Giao diện web Streamlit cho chatbot Jollibee."""

import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

from src.step_02_chatbot import (
    ChatAnswer,
    ChatService,
    OllamaClient,
    OllamaError,
    Retriever,
    build_search_index,
    get_settings,
    load_records,
    load_search_index,
)

st.set_page_config(
    page_title="Jollibee tư vấn",
    page_icon=":material/fastfood:",
    layout="centered",
    initial_sidebar_state="expanded",
)

SUGGESTIONS = {
    ":material/restaurant_menu: Các món ăn đơn lẻ": "Các món ăn đơn lẻ có gì?",
    ":material/fastfood: Các combo": "Jollibee có các combo nào?",
    ":material/list: Trong combo có gì": "Trong combo có gì?",
    ":material/restaurant: Gợi ý món dưới 100.000đ": "Gợi ý cho mình một phần ăn dưới 100.000 đồng.",
    ":material/storefront: Tìm cửa hàng": "Cho mình tìm cửa hàng Jollibee và giờ mở cửa.",
    ":material/celebration: Tiệc sinh nhật": "Jollibee có dịch vụ tổ chức tiệc sinh nhật không?",
    ":material/local_offer: Khuyến mãi": "Khuyến mãi đang có và áp dụng thế nào?",
}
LOCAL_OLLAMA_HOSTS = {"127.0.0.1", "localhost", "::1"}
ENABLED_VALUES = {"1", "true", "yes", "on"}


@st.cache_resource(show_spinner=False, max_entries=4)
def load_retriever(
    path_text: str,
    modified_ns: int,
    index_path_text: str,
    index_modified_ns: int,
    base_url: str,
    chat_model: str,
    embed_model: str,
    auto_build: bool,
) -> Retriever:
    del modified_ns, index_modified_ns
    records = load_records(Path(path_text))
    index_path = Path(index_path_text)
    dense_index = load_search_index(index_path, records, embed_model)
    if dense_index is None and auto_build:
        client = OllamaClient(base_url, chat_model, embed_model)
        healthy, _ = client.health()
        if healthy:
            try:
                dense_index = build_search_index(index_path, records, client)
            except (OllamaError, OSError, ValueError):
                dense_index = None
    return Retriever(records, dense_index)


@st.cache_data(ttl=20, max_entries=4, show_spinner=False)
def ollama_status(base_url: str, chat_model: str, embed_model: str) -> tuple[bool, str]:
    return OllamaClient(base_url, chat_model, embed_model).health()


def is_local_ollama_url(base_url: str) -> bool:
    return urlparse(base_url).hostname in LOCAL_OLLAMA_HOSTS


def find_ollama_executable() -> Path | None:
    command = shutil.which("ollama")
    if command:
        return Path(command)

    candidates: list[Path] = []
    for variable, suffix in (
        ("LOCALAPPDATA", Path("Programs/Ollama/ollama.exe")),
        ("LOCALAPPDATA", Path("Ollama/ollama.exe")),
        ("ProgramFiles", Path("Ollama/ollama.exe")),
    ):
        root = os.getenv(variable)
        if root:
            candidates.append(Path(root) / suffix)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def start_local_ollama(
    base_url: str, chat_model: str, embed_model: str, wait_seconds: float = 8.0
) -> tuple[bool, str]:
    if not is_local_ollama_url(base_url):
        return False, "Không tự khởi động vì OLLAMA_BASE_URL không phải localhost."

    client = OllamaClient(base_url, chat_model, embed_model)
    healthy, version = client.health()
    if healthy:
        return True, f"Ollama {version} đang chạy."

    executable = find_ollama_executable()
    if executable is None:
        return False, "Không tìm thấy Ollama. Hãy cài Ollama rồi mở lại ứng dụng."

    try:
        command = [str(executable), "serve"]
        if os.name == "nt":
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=(
                    subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                ),
            )
        else:
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
    except OSError as exc:
        return False, f"Không thể chạy Ollama: {exc}"

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        healthy, version = client.health()
        if healthy:
            return True, f"Đã khởi động Ollama {version}."
        time.sleep(0.4)
    return False, "Đã gọi Ollama nhưng API chưa sẵn sàng. Hãy thử lại sau vài giây."


@st.cache_resource(show_spinner=False)
def auto_start_ollama(
    base_url: str, chat_model: str, embed_model: str
) -> tuple[bool, str]:
    return start_local_ollama(base_url, chat_model, embed_model)


def render_order_action(order_url: str, key: str) -> None:
    st.link_button(
        "Đặt món trên kênh chính thức",
        order_url,
        key=key,
        icon=":material/shopping_bag:",
        type="primary",
        width="stretch",
    )


settings = get_settings()
st.session_state.setdefault("messages", [])
st.title("Jollibee tư vấn")
st.caption("Hỏi về món ăn, giá, cửa hàng, khuyến mãi và dịch vụ Jollibee Việt Nam.")

auto_start_result: tuple[bool, str] | None = None
auto_start_enabled = (
    os.getenv("OLLAMA_AUTOSTART", "true").strip().casefold() in ENABLED_VALUES
)
if auto_start_enabled and is_local_ollama_url(settings.ollama_base_url):
    healthy_before_start, _ = ollama_status(
        settings.ollama_base_url, settings.chat_model, settings.embed_model
    )
    if not healthy_before_start:
        auto_start_result = auto_start_ollama(
            settings.ollama_base_url, settings.chat_model, settings.embed_model
        )
        if auto_start_result[0]:
            ollama_status.clear()

knowledge_exists = settings.knowledge_file.exists()
modified_ns = settings.knowledge_file.stat().st_mtime_ns if knowledge_exists else 0
index_exists = settings.search_index_file.exists()
index_modified_ns = settings.search_index_file.stat().st_mtime_ns if index_exists else 0
index_auto_build = (
    os.getenv("SEARCH_INDEX_AUTOBUILD", "true").strip().casefold() in ENABLED_VALUES
)
retriever = load_retriever(
    str(settings.knowledge_file),
    modified_ns,
    str(settings.search_index_file),
    index_modified_ns,
    settings.ollama_base_url,
    settings.chat_model,
    settings.embed_model,
    index_auto_build,
)
client = OllamaClient(
    settings.ollama_base_url,
    settings.chat_model,
    settings.embed_model,
    settings.ollama_keep_alive,
    settings.num_ctx,
    settings.num_predict,
)
service = ChatService(retriever, client, settings.top_k, settings.retrieval_min_score)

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
        if auto_start_result is not None:
            st.caption(auto_start_result[1])
        if find_ollama_executable() is not None and is_local_ollama_url(
            settings.ollama_base_url
        ):
            if st.button(
                "Khởi động lại Ollama",
                icon=":material/play_arrow:",
                width="stretch",
                key="start_ollama",
            ):
                with st.spinner("Đang khởi động Ollama..."):
                    started, message = start_local_ollama(
                        settings.ollama_base_url,
                        settings.chat_model,
                        settings.embed_model,
                    )
                ollama_status.clear()
                auto_start_ollama.clear()
                if started:
                    st.rerun()
                st.error(message, title="Không khởi động được Ollama")
        else:
            st.link_button(
                "Cài Ollama",
                "https://ollama.com/download/windows",
                icon=":material/download:",
                width="stretch",
            )
    st.caption(f"Chat model: `{settings.chat_model}`")
    st.caption(f"Embedding: `{settings.embed_model}`")
    last_timings = st.session_state.get("last_timings")
    if isinstance(last_timings, dict) and last_timings:
        total_ms = float(last_timings.get("total", 0))
        first_ms = float(last_timings.get("first_token", 0))
        timing_text = f"Lượt gần nhất: {total_ms / 1000:.2f} giây"
        if first_ms > 0:
            timing_text += f" · phản hồi đầu {first_ms / 1000:.2f} giây"
        st.caption(timing_text)
    if st.button("Xóa hội thoại", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.session_state.last_timings = {}
        st.rerun()
    st.caption("Đồ án thử nghiệm, không phải kênh chăm sóc khách hàng chính thức.")

if not knowledge_exists:
    st.error(
        "Chạy `python -m src.step_01_ingest` để tạo `data/knowledge_base.jsonl` trước khi sử dụng.",
        title="Chưa có dữ liệu",
    )
    st.stop()

if not st.session_state.messages:
    with st.chat_message("assistant", avatar=":material/fastfood:"):
        st.markdown(
            "Dạ, em chào anh/chị! Em có thể hỗ trợ xem món ăn, combo, giá tham khảo "
            "và tìm cửa hàng Jollibee. Anh/chị muốn em tư vấn gì ạ?"
        )

for message_index, message in enumerate(st.session_state.messages):
    avatar = ":material/fastfood:" if message["role"] == "assistant" else None
    with st.chat_message(str(message["role"]), avatar=avatar):
        st.markdown(str(message["content"]))
        if message["role"] == "assistant" and message.get("action") == "order":
            render_order_action(settings.order_url, f"order_history_{message_index}")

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
        turn_started = time.perf_counter()
        with st.status(
            ":shimmer[Đang tìm thông tin phù hợp]", type="compact"
        ) as status:
            prepared = service.prepare(prompt, prior_history)
            status.update(label=prepared.retrieval_mode, state="complete")
        if prepared.immediate is not None:
            answer = prepared.immediate
            st.markdown(answer.text)
        else:
            stream_metrics = {"first_chunk": 0.0}
            generation_started = time.perf_counter()

            def measured_stream():
                for chunk in service.stream_prepared(prepared):
                    if stream_metrics["first_chunk"] == 0:
                        stream_metrics["first_chunk"] = (
                            time.perf_counter() - turn_started
                        ) * 1000
                    yield chunk

            streamed_text = st.write_stream(measured_stream())
            answer = ChatAnswer(
                text=str(streamed_text),
                sources=prepared.sources,
                retrieval_mode=prepared.retrieval_mode,
                used_model=True,
                action=prepared.action,
                route=prepared.route,
                timings_ms={
                    "retrieval": prepared.retrieval_ms,
                    "first_token": stream_metrics["first_chunk"],
                    "generation": (time.perf_counter() - generation_started) * 1000,
                    "total": (time.perf_counter() - turn_started) * 1000,
                },
            )
        if answer.action == "order":
            render_order_action(
                settings.order_url, f"order_current_{len(st.session_state.messages)}"
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.text,
            "action": answer.action,
            "source_ids": [record.id for record in answer.sources],
            "route": answer.route,
            "timings_ms": answer.timings_ms,
        }
    )
    st.session_state.last_timings = answer.timings_ms
