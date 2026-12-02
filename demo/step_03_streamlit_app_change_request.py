from __future__ import annotations

# Giao diện web Streamlit cho chatbot Jollibee.

import os
import json
import re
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
    page_icon="https://jollibee.com.vn/static/version1724258538/frontend/Jollibee/default/vi_VN/images/logo.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SUGGESTIONS = {
    "Khám phá thực đơn": "Các món ăn đơn lẻ có gì?",
    "Ưu đãi & khuyến mãi": "Khuyến mãi đang có và áp dụng thế nào?",
    "Tiệc sinh nhật": "Jollibee có dịch vụ tổ chức tiệc sinh nhật không?",
    "Combo": "Jollibee có các combo nào?",
    "Combo gồm gì": "Trong combo có gì?",
    "Món dưới 100.000đ": "Gợi ý cho mình một phần ăn dưới 100.000 đồng.",
    "Tìm cửa hàng": "Cho mình tìm cửa hàng Jollibee và giờ mở cửa.",
    "Giao hàng": "Jollibee có giao hàng không?",
}
LEFT_TOPIC_BUTTONS = [
    ("Khám phá thực đơn", "🍽️"),
    ("Ưu đãi & khuyến mãi", "🏷️"),
    ("Tiệc sinh nhật", "🎉"),
]
QUICK_ACTIONS = [
    ("Thực đơn", "Các món ăn đơn lẻ có gì?"),
    ("Giao hàng", "Jollibee có giao hàng không?"),
    ("Khuyến mãi", "Khuyến mãi đang có và áp dụng thế nào?"),
    ("Sinh nhật", "Jollibee có dịch vụ tổ chức tiệc sinh nhật không?"),
]
LOCAL_OLLAMA_HOSTS = {"127.0.0.1", "localhost", "::1"}
ENABLED_VALUES = {"1", "true", "yes", "on"}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --jb-red: #e21b22;
            --jb-red-dark: #bf1218;
            --jb-yellow: #ffd54f;
            --jb-cream: #fff8f3;
            --jb-light: #fffdfb;
            --jb-border: #f0d8c8;
            --jb-text: #2c1714;
            --jb-muted: #8f7c72;
            --jb-green: #2fbf71;
            --jb-shadow: 0 20px 40px rgba(111, 35, 20, 0.10);
            --jb-radius-xl: 28px;
            --jb-radius-lg: 20px;
            --jb-radius-md: 16px;
        }

        .stApp {
            background: linear-gradient(135deg, #fff7ef 0%, #fffdfb 40%, #fff0ef 100%);
            color: var(--jb-text);
        }

        .main .block-container {
            max-width: 1180px;
            padding-top: 0.8rem;
            padding-bottom: 1.5rem;
        }

        header[data-testid="stHeader"] {
            background: rgba(255,255,255,0);
        }

        [data-testid="stSidebarCollapsedControl"] {
            margin-top: 0.35rem;
        }

        .jb-left-card {
            min-height: 760px;
            background:
                radial-gradient(circle at top left, rgba(255,255,255,.12) 0, rgba(255,255,255,0) 28%),
                radial-gradient(circle at bottom right, rgba(255,255,255,.10) 0, rgba(255,255,255,0) 34%),
                linear-gradient(180deg, #ef171e 0%, #da1017 100%);
            border-radius: 34px;
            color: white;
            box-shadow: var(--jb-shadow);
            padding: 2rem 1.6rem 1.4rem 1.6rem;
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.14);
        }

        .jb-left-card::after {
            content: "";
            position: absolute;
            width: 340px;
            height: 340px;
            right: -130px;
            top: 170px;
            border-radius: 50%;
            border: 1px solid rgba(255,255,255,.18);
        }

        .jb-brand-row {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 2rem;
        }

        .jb-brand-avatar,
        .jb-chat-avatar {
            width: 84px;
            height: 84px;
            border-radius: 28px;
            background: rgba(255,255,255,0.96);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 42px;
            box-shadow: 0 8px 24px rgba(0,0,0,.12);
        }

        .jb-chat-avatar {
            width: 56px;
            height: 56px;
            border-radius: 18px;
            font-size: 28px;
        }

        .jb-brand-small {
            font-size: 0.86rem;
            letter-spacing: 0.18em;
            opacity: 0.88;
            text-transform: uppercase;
            font-weight: 700;
        }

        .jb-brand-title {
            font-size: 3rem;
            line-height: 1.02;
            font-weight: 800;
            margin: 0.25rem 0 0 0;
        }

        .jb-welcome-chip {
            display: inline-block;
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.18);
            border-radius: 999px;
            padding: 0.5rem 0.9rem;
            font-size: 0.98rem;
            font-weight: 700;
            margin-bottom: 1.5rem;
        }

        .jb-left-hero {
            position: relative;
            z-index: 1;
        }

        .jb-left-hero h2 {
            margin: 0;
            font-size: 4rem;
            line-height: 1.02;
            font-weight: 900;
        }

        .jb-left-hero h2 span {
            color: var(--jb-yellow);
        }

        .jb-left-hero p {
            margin-top: 1.4rem;
            font-size: 1.35rem;
            line-height: 1.7;
            color: rgba(255,255,255,.96);
            max-width: 28rem;
        }

        .jb-topic-heading {
            margin: 2.4rem 0 0.8rem 0;
            font-size: 1rem;
            letter-spacing: 0.08em;
            font-weight: 800;
            text-transform: uppercase;
            color: rgba(255,255,255,.88);
        }

        .jb-note {
            position: absolute;
            left: 1.6rem;
            right: 1.6rem;
            bottom: 1.15rem;
            font-size: 0.95rem;
            color: rgba(255,255,255,.92);
        }

        .jb-chat-shell {
            background: rgba(255,255,255,.78);
            border: 1px solid rgba(229, 202, 188, .9);
            border-radius: 34px;
            box-shadow: var(--jb-shadow);
            overflow: hidden;
        }

        .jb-chat-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 1.35rem 1.6rem;
            border-bottom: 1px solid #eee2d9;
            background: rgba(255,255,255,.9);
        }

        .jb-chat-header-left {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .jb-chat-name {
            font-size: 2rem;
            font-weight: 800;
            color: var(--jb-text);
            line-height: 1.1;
            margin-bottom: 0.2rem;
        }

        .jb-demo-badge {
            display: inline-flex;
            align-items: center;
            gap: .25rem;
            font-size: 0.78rem;
            font-weight: 800;
            color: var(--jb-red);
            background: #fff1f1;
            border: 1px solid #ffd9db;
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            vertical-align: middle;
            margin-left: .45rem;
        }

        .jb-status-line {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            color: var(--jb-muted);
            font-size: 1rem;
            font-weight: 600;
        }

        .jb-status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
        }

        .jb-status-dot.ok {
            background: var(--jb-green);
            box-shadow: 0 0 0 6px rgba(47, 191, 113, .12);
        }

        .jb-status-dot.warn {
            background: #f0ad4e;
            box-shadow: 0 0 0 6px rgba(240, 173, 78, .15);
        }

        .jb-chat-body {
            min-height: 560px;
            background: linear-gradient(180deg, rgba(255,255,255,.88) 0%, rgba(255,252,247,.96) 100%);
            padding: 1.4rem 1.5rem 0.8rem 1.5rem;
        }

        .jb-day-sep {
            text-align: center;
            color: #a89a92;
            font-weight: 600;
            margin: 0.15rem 0 1.1rem 0;
        }

        .jb-empty {
            padding: 1.3rem 1rem 0.75rem;
            text-align: center;
        }

        .jb-empty h2 {
            margin: 0.7rem 0 0.4rem 0;
            font-size: 2.4rem;
            line-height: 1.15;
            color: var(--jb-text);
        }

        .jb-empty p {
            color: var(--jb-muted);
            font-size: 1.12rem;
            margin-bottom: 1.25rem;
        }

        .jb-assist-card {
            margin: 0 auto 1.2rem auto;
            max-width: 720px;
            background: #fffdfc;
            border: 1px solid #f3e2d8;
            border-radius: 22px;
            padding: 1.35rem 1.3rem;
            text-align: left;
            color: var(--jb-text);
            box-shadow: 0 12px 28px rgba(123, 47, 23, .06);
        }

        .jb-assist-card small {
            color: var(--jb-muted);
        }

        [data-testid="stChatMessage"] {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
            margin-bottom: 1rem;
        }

        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"],
        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"],
        [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarUser"] {
            border-radius: 18px !important;
            background: #fff !important;
            border: 1px solid #f0ddd2 !important;
            width: 2.9rem !important;
            height: 2.9rem !important;
            box-shadow: 0 8px 18px rgba(0,0,0,.06);
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
            background: #fffdfa;
            border: 1px solid #efe0d6;
            border-radius: 22px;
            padding: 0.95rem 1rem;
            box-shadow: 0 10px 25px rgba(113, 38, 22, 0.05);
        }

        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            font-size: 1.05rem;
            line-height: 1.7;
            color: var(--jb-text);
        }

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {
            background: linear-gradient(180deg, #ef2f36 0%, #da1f26 100%);
            border-color: #c8181f;
        }

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p,
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] li {
            color: white !important;
        }

        .jb-quick-wrap {
            padding: 0.2rem 1.5rem 0.3rem;
            border-top: 1px solid #f0e4db;
            background: rgba(255,255,255,.86);
        }

        .jb-input-note {
            text-align: center;
            color: var(--jb-muted);
            font-size: 0.95rem;
            padding: 0.35rem 0 1rem;
        }

        [data-testid="stChatInput"] {
            padding: 0.75rem 1.2rem 1.15rem;
            background: transparent;
        }

        [data-testid="stChatInput"] > div {
            border-radius: 22px !important;
            border: 1.5px solid #efcfb6 !important;
            background: #fffaf0 !important;
            box-shadow: 0 10px 28px rgba(120, 62, 27, .07);
        }

        [data-testid="stChatInput"] textarea {
            color: var(--jb-text) !important;
            font-size: 1.03rem !important;
        }

        [data-testid="stChatInputSubmitButton"] button {
            background: linear-gradient(180deg, #ef1c23 0%, #d9151c 100%) !important;
            color: white !important;
            border-radius: 16px !important;
            width: 44px !important;
            height: 44px !important;
            box-shadow: 0 12px 22px rgba(226, 27, 34, 0.28);
            border: none !important;
        }

        [data-testid="stBaseButton-secondary"] {
            border-radius: 18px !important;
            border: 1px solid #f0c8b3 !important;
            background: rgba(255,255,255,.72) !important;
            color: var(--jb-text) !important;
            font-weight: 700 !important;
        }

        [data-testid="stBaseButton-secondary"]:hover {
            border-color: #eb8d62 !important;
            color: var(--jb-red) !important;
        }

        [data-testid="stBaseButton-primary"] {
            border-radius: 18px !important;
            background: linear-gradient(180deg, #ef1c23 0%, #d9151c 100%) !important;
            color: white !important;
            border: none !important;
            font-weight: 800 !important;
        }

        .jb-divider-space {
            height: 0.55rem;
        }

        @media (max-width: 1100px) {
            .jb-left-card {
                min-height: auto;
            }
            .jb-left-hero h2,
            .jb-brand-title,
            .jb-chat-name {
                font-size: 2.3rem;
            }
            .jb-empty h2 {
                font-size: 1.8rem;
            }
        }

        /* HAI KHUNG LÀ STREAMLIT CONTAINER THẬT */
        .st-key-bee_brand_panel {
            min-height: 615px; padding: 23px 23px 18px;
            border-radius: 30px;
            background: linear-gradient(165deg, #ee1a20, #d91019);
            color: white; box-shadow: 0 22px 50px #8a191526;
        }
        .st-key-bee_brand_panel [data-testid="stMarkdownContainer"] p,
        .st-key-bee_brand_panel [data-testid="stCaptionContainer"] {
            color: white !important;
        }
        .bee-brand-mark {display:flex;align-items:center;gap:12px;margin-bottom:30px}
        .bee-brand-mark .bee-logo {width:58px;height:58px;border-radius:22px;background:#fff;
            display:flex;align-items:center;justify-content:center;font-size:42px}
        .bee-brand-mark .bee-logo img,
        .bee-small-avatar img,
        .bee-empty-avatar img {
            display: block;
            width: 92%;
            height: 92%;
            object-fit: contain;
            border-radius: inherit;
        }
        .bee-brand-mark small {font-weight:800;letter-spacing:2px;color:#ffdbd9}
        .bee-brand-mark h2 {font-size:29px;color:white;margin:0;line-height:1.15}
        .bee-greeting {display:inline-block;padding:10px 17px;background:#ffffff24;
            border-radius:100px;font-weight:700;color:white;margin-bottom:12px}
        .bee-hero {font-size:clamp(29px,3vw,43px);font-weight:900;line-height:1.13;color:white;margin-bottom:15px}
        .bee-hero strong {color:#ffe66d}
        .bee-description {font-size:14px!important;line-height:1.55!important;max-width:360px;margin-bottom:28px!important}
        .bee-topics {font-size:13px!important;letter-spacing:1.5px;font-weight:800;margin-bottom:15px!important}
        .st-key-bee_brand_panel [data-testid="stBaseButton-secondary"] {
            display:block;background:#ffffff1c!important;border:1px solid #ffffff50!important;
            border-radius:16px!important;color:white!important;text-align:left!important;
            min-height:43px;font-size:13px!important;box-shadow:none!important;
        }
        .st-key-bee_brand_panel [data-testid="stBaseButton-secondary"]:hover {background:#ffffff30!important}
        .st-key-bee_brand_panel [data-testid="stCaptionContainer"] {margin-top:12px;font-size:11px!important}
        .st-key-bee_chat_panel {min-height:615px;background:white;padding:16px 20px 12px;
            border:1px solid #f3e4e2;border-radius:30px;box-shadow:0 22px 50px #8a191513}
        .bee-header {display:flex;align-items:center;gap:12px;min-height:51px}
        .bee-small-avatar {height:48px;width:48px;border:1px solid #f2e5e0;border-radius:20px;
            background:#fffaf9;display:flex;align-items:center;justify-content:center;font-size:34px}
        .bee-header-name {font-size:18px;font-weight:850;color:#301a15;white-space:nowrap}
        .bee-header-name span {font-size:10px;background:#fff0f1;color:#d71321;
            padding:5px 8px;border-radius:6px;vertical-align:middle}
        .bee-online {font-size:11px;color:#8f8178;margin-top:4px}
        .bee-online i {display:inline-block;width:9px;height:9px;margin-right:8px;border-radius:50%}
        .bee-online i.ok {background:#28bc70}
        .bee-online i.warn {background:#e4a340}
        .st-key-bee_message_area {background:#fffdfc;border-radius:18px;padding:10px 6px}
        .bee-empty {text-align:center;padding:10px 8px 0;color:#251916}
        .bee-empty-avatar {display:flex;align-items:center;justify-content:center;font-size:42px;
            width:60px;height:60px;margin:0 auto 10px;border-radius:20px;background:#fff6f4;
            box-shadow:0 10px 26px #ceaaa523}
        .bee-empty h2 {font-size:21px;color:#251916;margin-bottom:7px}
        .bee-empty p {font-size:13px;color:#958a83;margin-bottom:18px}
        .bee-intro-message {text-align:left;background:#f7f5f4;border-radius:22px;
            padding:15px;font-size:13px;line-height:1.55}
        .bee-intro-message small {display:inline-block;margin-top:10px;color:#968b86}
        .st-key-bee_chat_panel [data-testid="stChatInput"] {position:static!important;padding:0!important}
        .st-key-bee_chat_panel [data-testid="stChatInput"] > div {border-radius:20px!important;
            border:1px solid #f1cbb9!important;background:#fffdf9!important}
        .st-key-bee_chat_panel [data-testid="stCaptionContainer"] {text-align:center;color:#a29892}
        .st-key-bee_chat_panel [data-testid="stBaseButton-secondary"] {font-size:13px!important;
            border:1px solid #f4dcda!important;border-radius:18px!important}
        @media (max-width:850px) {
            .st-key-bee_brand_panel {min-height:auto;padding:24px}
            .bee-brand-mark {margin-bottom:25px}
            .bee-description {margin-bottom:20px!important}
            .st-key-bee_chat_panel {min-height:auto;padding:16px}
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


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


def queue_prompt(text: str) -> None:
    st.session_state.queued_prompt = text


# Change Request: khong xac nhan muc giam chua duoc kiem chung.
# Kiem tra o truoc luong RAG de ca che do fallback va Ollama deu tuan thu.
def discount_confirmation_percent(question: str) -> int | None:
    """Tim muc giam cu the neu cau hoi yeu cau xac nhan giam/sale X%."""
    q = question.casefold()
    percent = re.search(r"(?<!\d)(\d{1,3})\s*%", q)
    if not percent:
        return None
    # Chi xu ly yeu cau giam gia, khong chan cau hoi phan tram khac.
    discount_terms = re.search(r"\b(?:sale|discount|off)\b|giảm|khuyến mãi|ưu đãi", q)
    if not discount_terms:
        return None
    # Cau hoi khuyen mai chung khong co X% da tu dong di luong cu.
    return int(percent.group(1))


def verified_discount_response(question: str, promotions_path: Path) -> str | None:
    """Tra ve phan hoi an toan neu khach hoi giam X%; None neu khong phai."""
    percentage = discount_confirmation_percent(question)
    if percentage is None:
        return None

    # Doc du lieu chuong trinh khuyen mai, khong tin noi dung do LLM tu tao.
    # Chi cong nhan muc giam khi co truong cau truc va ngay hieu luc da xac minh.
    trusted: list[dict] = []
    references: list[tuple[str, str]] = []
    if promotions_path.is_file():
        for line in promotions_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(row, dict):
                continue
            url = row.get("source_url")
            if isinstance(url, str) and url.startswith(("https://", "http://")):
                references.append((str(row.get("title") or "Thông tin khuyến mãi"), url))
            try:
                listed_discount = int(row.get("discount_percent"))
            except (TypeError, ValueError):
                continue
            if listed_discount != percentage or row.get("verified_dates") is not True:
                continue
            # Neu thieu ngay bat dau/ket thuc thi chua du can cu ve hieu luc.
            try:
                from datetime import date
                today = date.today()
                start = date.fromisoformat(str(row.get("start_date", "")))
                end = date.fromisoformat(str(row.get("end_date", "")))
            except (ValueError, TypeError):
                continue
            if start <= today <= end and isinstance(url, str) and url.startswith("https://"):
                trusted.append(row)

    if trusted:
        row = trusted[0]
        title = str(row.get("title") or "Chương trình khuyến mãi")
        url = str(row["source_url"])
        return (
            f"Dạ, theo thông tin khuyến mãi đã được xác minh trong dữ liệu, "
            f"chương trình **{title}** có mức giảm **{percentage}%** "
            f"trong thời gian hiệu lực đã ghi nhận. "
            f"Anh/chị vui lòng kiểm tra điều kiện áp dụng tại [nguồn chương trình]({url}) "
            f"hoặc xác nhận với cửa hàng trước khi mua."
        )

    # Nguon la link tham khao ve khuyen mai; KHONG phai chung cu co/khong co muc giam.
    if references:
        title, url = references[0]
        source_line = f"Nguồn thông tin khuyến mãi để tham khảo: [{title}]({url})."
    else:
        source_line = "Nguồn thông tin: [Trang chính thức Jollibee](https://jollibee.com.vn/)."
    return (
        f"Dạ, hiện em **chưa xác minh được mức giảm {percentage}%** từ "
        "dữ liệu khuyến mãi đã được kiểm chứng, nên chưa thể khẳng định "
        "Jollibee đang áp dụng mức giảm này. "
        f"{source_line} "
        "Anh/chị vui lòng kiểm tra điều kiện và thời gian áp dụng trên kênh chính thức "
        "hoặc hỏi nhân viên cửa hàng để được xác nhận."
    )


inject_styles()
settings = get_settings()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("queued_prompt", "")
st.session_state.setdefault("last_timings", {})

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

healthy, version = ollama_status(
    settings.ollama_base_url, settings.chat_model, settings.embed_model
)
status_text = "Sẵn sàng hỗ trợ bạn" if healthy else "Chế độ dự phòng"
status_class = "ok" if healthy else "warn"

with st.sidebar:
    st.header("Trạng thái hệ thống")
    st.metric("Tài liệu", f"{len(retriever.records):,}", border=True)
    if healthy:
        st.success(f"Ollama {version}", title="Model local đã sẵn sàng")
    else:
        st.warning(
            "Chatbot vẫn tra cứu được dữ liệu, nhưng có thể trả lời ở chế độ dự phòng.",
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
    st.caption("Đồ án học tập, không phải kênh chăm sóc khách hàng chính thức của Jollibee.")

if not knowledge_exists:
    st.error(
        "Chạy `python -m src.step_01_ingest` để tạo `data/knowledge_base.jsonl` trước khi sử dụng.",
        title="Chưa có dữ liệu",
    )
    st.stop()

# Giao diện dùng container Streamlit thật. Không bọc widget bằng thẻ HTML rời.
left_col, right_col = st.columns([0.85, 1.8], gap="medium", vertical_alignment="top")

with left_col:
    with st.container(key="bee_brand_panel"):
        st.markdown(
            """<div class="bee-brand-mark"><span class="bee-logo"><img src="https://jollibee.com.vn/static/version1724258538/frontend/Jollibee/default/vi_VN/images/logo.png" alt="Logo Jollibee"></span>
            <div><small>TRỢ LÝ ẢO · DEMO</small><h2>Jollibee</h2></div></div>""",
            unsafe_allow_html=True,
        )
        st.markdown('<span class="bee-greeting">Chào mừng bạn!</span>', unsafe_allow_html=True)
        st.markdown(
            '<div class="bee-hero">Hỏi gì cũng<br><strong>cứ hỏi Bee!</strong></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="bee-description">Tìm hiểu thực đơn, ưu đãi, đặt hàng và dịch vụ Jollibee qua chatbot mẫu của chúng mình.</p>',
            unsafe_allow_html=True,
        )
        st.markdown('<p class="bee-topics">CHỦ ĐỀ PHỔ BIẾN</p>', unsafe_allow_html=True)
        for topic_label, topic_icon in LEFT_TOPIC_BUTTONS:
            st.button(
                f"{topic_icon}  {topic_label}  ↗",
                key=f"left_topic_{topic_label}",
                use_container_width=True,
                on_click=queue_prompt,
                args=(SUGGESTIONS[topic_label],),
            )
        st.caption("Đồ án học tập, không phải kênh chính thức của Jollibee.")

with right_col:
    with st.container(key="bee_chat_panel"):
        heading, clear_slot = st.columns([7, 1], vertical_alignment="center")
        with heading:
            st.markdown(
                f"""<div class="bee-header"><div class="bee-small-avatar"><img src="https://jollibee.com.vn/static/version1724258538/frontend/Jollibee/default/vi_VN/images/logo.png" alt="Bee Jollibee"></div>
                <div><div class="bee-header-name">Trợ lý Jollibee <span>DEMO</span></div>
                <div class="bee-online"><i class="{status_class}"></i>{status_text}</div></div></div>""",
                unsafe_allow_html=True,
            )
        with clear_slot:
            if st.button("🗑", key="clear_top", help="Xóa hội thoại", use_container_width=True):
                st.session_state.messages = []
                st.session_state.last_timings = {}
                st.rerun()

        st.divider()
        with st.container(height=365, border=False, key="bee_message_area"):
            if not st.session_state.messages:
                st.markdown(
                    """<div class="bee-empty"><div class="bee-empty-avatar"><img src="https://jollibee.com.vn/static/version1724258538/frontend/Jollibee/default/vi_VN/images/logo.png" alt="Bee Jollibee"></div>
                    <h2>Xin chào, mình là Bee!</h2>
                    <p>Mình có thể giúp gì cho bạn hôm nay?</p>
                    <div class="bee-intro-message">Bạn muốn tìm hiểu thực đơn, đặt hàng hay chương trình khuyến mãi? Hãy nhắn cho mình nhé!<br>
                    <small>Bee · Trợ lý demo</small></div></div>""",
                    unsafe_allow_html=True,
                )
            for message_index, message in enumerate(st.session_state.messages):
                avatar = "https://jollibee.com.vn/static/version1724258538/frontend/Jollibee/default/vi_VN/images/logo.png" if message["role"] == "assistant" else None
                with st.chat_message(str(message["role"]), avatar=avatar):
                    st.markdown(str(message["content"]))
                    if message["role"] == "assistant" and message.get("action") == "order":
                        render_order_action(settings.order_url, f"order_history_{message_index}")

            # Ưu tiên câu hỏi đã được nhấn trên các nút gợi ý.
            chosen_prompt = st.session_state.pop("queued_prompt", "")
            chat_prompt = None
            if chosen_prompt:
                prompt = chosen_prompt
            else:
                prompt = None

            if prompt:
                prior_history = list(st.session_state.messages)
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant", avatar="https://jollibee.com.vn/static/version1724258538/frontend/Jollibee/default/vi_VN/images/logo.png"):
                    turn_started = time.perf_counter()
                    # Chan khang dinh muc giam chua xac minh TRUOC RAG/Ollama.
                    promotions_path = settings.knowledge_file.parent / "promotions.jsonl"
                    discount_reply = verified_discount_response(prompt, promotions_path)
                    if discount_reply is not None:
                        answer = ChatAnswer(
                            text=discount_reply,
                            sources=[],
                            retrieval_mode="Kiểm chứng mức giảm khuyến mãi",
                            used_model=False,
                            action=None,
                            route="promotion_verification",
                            timings_ms={"total": (time.perf_counter() - turn_started) * 1000},
                        )
                        st.markdown(answer.text)
                    else:
                        with st.status(":material/search: Đang tìm thông tin phù hợp", expanded=False) as status:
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
                        render_order_action(settings.order_url, f"order_current_{len(st.session_state.messages)}")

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
                # Ghi các câu hỏi demo vào MySQL để dashboard thống kê; lỗi DB không ngắt chatbot.
                if os.getenv("MYSQL_LOGGING", "false").lower() in {"1", "true", "yes"}:
                    try:
                        from src.database_service import write_chat
                        write_chat(prompt, answer.text, answer.route)
                    except Exception as db_error:
                        st.session_state["db_log_error"] = str(db_error)
                st.rerun()

        quick_cols = st.columns(len(QUICK_ACTIONS), gap="small")
        for idx, ((label, question), col) in enumerate(zip(QUICK_ACTIONS, quick_cols)):
            with col:
                st.button(
                    label,
                    key=f"quick_{idx}",
                    use_container_width=True,
                    on_click=queue_prompt,
                    args=(question,),
                )

        prompt_text = st.chat_input("Nhập câu hỏi của bạn...", key="chat_prompt", max_chars=1000)
        st.caption("Câu trả lời dựa trên dữ liệu mẫu, có thể chưa cập nhật.")

        if prompt_text:
            queue_prompt(prompt_text)
            st.rerun()
