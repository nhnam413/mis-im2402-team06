from __future__ import annotations

"""Các thành phần dữ liệu, tìm kiếm, Ollama và hội thoại."""

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

# 2.1. Cấu hình ứng dụng
ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    chat_model: str
    embed_model: str
    top_k: int
    knowledge_file: Path
    order_url: str


def get_settings() -> Settings:
    raw_path = Path(os.getenv("KNOWLEDGE_FILE", "data/knowledge_base.jsonl"))
    knowledge_file = raw_path if raw_path.is_absolute() else ROOT_DIR / raw_path
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip(
            "/"
        ),
        chat_model=os.getenv("CHAT_MODEL", "qwen3:1.7b"),
        embed_model=os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b"),
        top_k=max(1, int(os.getenv("TOP_K", "5"))),
        knowledge_file=knowledge_file,
        order_url=os.getenv("ORDER_URL", "https://jollibee.com.vn/"),
    )


# 2.2. Mô hình và xử lý dữ liệu tri thức
SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹĐđ]+", re.UNICODE)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = SPACE_RE.sub(" ", str(value).replace("\xa0", " ")).strip()
    return "" if text.casefold() in {"#n/a", "nan", "none"} else text


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(char for char in normalized if unicodedata.category(char) != "Mn")


def normalize_key(text: str) -> str:
    return " ".join(WORD_RE.findall(strip_accents(clean_text(text)).casefold()))


def tokenize(text: str) -> list[str]:
    tokens = WORD_RE.findall(strip_accents(clean_text(text)).casefold())
    canonical = {"my": "mi", "jolibee": "jollibee"}
    return [canonical.get(token, token) for token in tokens]


def stable_id(record_type: str, source_url: str, title: str) -> str:
    raw = f"{record_type}|{source_url}|{normalize_key(title)}".encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def infer_label(record_type: str, title: str = "", category: str = "") -> str:
    """Suy ra label cho dữ liệu cũ chưa có trường label."""
    if record_type == "store":
        return "address"
    if record_type != "menu":
        return record_type
    normalized_title = normalize_key(title)
    normalized_category = normalize_key(category)
    combo_categories = {"bbcs", "combo ban chay", "mon moi mon ngon"}
    if normalized_category in combo_categories or normalized_title.startswith("combo "):
        return "combo"
    return "dish"


@dataclass
class KnowledgeRecord:
    id: str
    type: str
    title: str
    content: str
    source_url: str
    source_name: str = "Jollibee Việt Nam"
    category: str = ""
    updated_at: str = ""
    price_vnd: int | None = None
    label: str = ""
    is_new: bool = False
    components: list[dict[str, Any]] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def search_text(self) -> str:
        alias_text = " ".join(self.aliases)
        component_text = " ".join(
            clean_text(component.get("raw_text") or component.get("name"))
            for component in self.components
        )
        freshness = "mới mới nhất" if self.is_new else ""
        return clean_text(
            f"{self.type} {self.label} {self.category} {self.title} "
            f"{alias_text} {component_text} {freshness} {self.content}"
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> KnowledgeRecord:
        allowed = set(cls.__dataclass_fields__)
        values = {key: value for key, value in payload.items() if key in allowed}
        if not values.get("label"):
            values["label"] = infer_label(
                str(values.get("type", "")),
                str(values.get("title", "")),
                str(values.get("category", "")),
            )
        return cls(**values)


def load_records(path: Path) -> list[KnowledgeRecord]:
    if not path.exists():
        return []
    records: list[KnowledgeRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(KnowledgeRecord.from_dict(json.loads(line)))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Dòng JSONL không hợp lệ: {line_number}") from exc
    return records


def save_records(path: Path, records: Iterable[KnowledgeRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    ordered = sorted(
        records, key=lambda item: (item.type, item.category, item.title, item.id)
    )
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in ordered:
            handle.write(
                json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n"
            )
    temp_path.replace(path)


def deduplicate(records: Iterable[KnowledgeRecord]) -> list[KnowledgeRecord]:
    by_id: dict[str, KnowledgeRecord] = {}
    for record in records:
        if not record.title or not record.content:
            continue
        existing = by_id.get(record.id)
        if existing is None or len(record.content) > len(existing.content):
            by_id[record.id] = record
    return list(by_id.values())


# 2.3. Kết nối model local Ollama
class OllamaError(RuntimeError):
    """Ollama không sẵn sàng hoặc trả về dữ liệu không hợp lệ."""


class OllamaClient:
    def __init__(self, base_url: str, chat_model: str, embed_model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.session = requests.Session()

    def health(self) -> tuple[bool, str]:
        try:
            response = self.session.get(f"{self.base_url}/api/version", timeout=(1, 3))
            response.raise_for_status()
            return True, str(response.json().get("version", "đang chạy"))
        except (requests.RequestException, ValueError) as exc:
            return False, str(exc)

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self.session.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embed_model, "input": texts, "truncate": True},
                timeout=(5, 180),
            )
            response.raise_for_status()
            embeddings = response.json().get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise OllamaError("Ollama không trả về đủ embedding")
            return embeddings
        except requests.RequestException as exc:
            raise OllamaError(f"Không gọi được embedding model: {exc}") from exc

    def chat(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.25, "top_p": 0.85, "num_ctx": 8192},
        }
        try:
            response = self.session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=(5, 180),
            )
            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "")
            if not content:
                raise OllamaError("Model không trả về nội dung")
            return str(content).strip()
        except requests.RequestException as exc:
            raise OllamaError(f"Không gọi được chat model: {exc}") from exc


# 2.4. Tìm kiếm dữ liệu
@dataclass
class SearchResult:
    record: KnowledgeRecord
    score: float


class Retriever:
    def __init__(self, records: list[KnowledgeRecord]) -> None:
        self.records = records
        self.corpus = [tokenize(record.search_text) for record in records]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(
        self, query: str, top_k: int = 5, candidate_k: int = 16
    ) -> list[SearchResult]:
        if not self.records or self.bm25 is None:
            return []
        query_tokens = tokenize(query)
        raw_scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=float)
        query_set = set(query_tokens)
        overlap = np.asarray(
            [len(query_set.intersection(tokens)) for tokens in self.corpus], dtype=float
        )
        scores = np.maximum(raw_scores, 0.0) + overlap
        normalized_query = normalize_key(query)
        if "combo" in query_tokens:
            scores += np.asarray(
                [1.5 if record.label == "combo" else 0.0 for record in self.records]
            )
        if "moi" in query_tokens or "moi nhat" in normalized_query:
            scores += np.asarray(
                [2.0 if record.is_new else 0.0 for record in self.records]
            )
        ranked = scores.argsort()[::-1][: max(top_k, candidate_k)]
        positive = [
            SearchResult(self.records[index], float(scores[index]))
            for index in ranked
            if scores[index] > 0
        ]
        return positive[: max(top_k, candidate_k)]

    def hybrid_search(
        self, query: str, client: OllamaClient, top_k: int = 5
    ) -> tuple[list[SearchResult], str]:
        lexical = self.search(query, top_k=top_k, candidate_k=max(12, top_k * 3))
        if not lexical:
            return [], "Không tìm thấy tài liệu phù hợp"
        try:
            texts = [query] + [result.record.search_text for result in lexical]
            vectors = np.asarray(client.embed(texts), dtype=float)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
            semantic = vectors[1:] @ vectors[0]
            lexical_scores = np.asarray(
                [result.score for result in lexical], dtype=float
            )
            lexical_scores /= max(float(lexical_scores.max()), 1e-9)
            combined = 0.55 * semantic + 0.45 * lexical_scores
            order = combined.argsort()[::-1][:top_k]
            return [
                SearchResult(lexical[index].record, float(combined[index]))
                for index in order
            ], "Tìm kiếm kết hợp"
        except (OllamaError, ValueError, TypeError):
            max_score = max(result.score for result in lexical)
            normalized = [
                SearchResult(result.record, result.score / max_score)
                for result in lexical[:top_k]
            ]
            return normalized, "Tìm kiếm từ khóa (embedding chưa sẵn sàng)"


def format_context(results: list[SearchResult]) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        record = result.record
        component_text = "; ".join(
            clean_text(component.get("raw_text") or component.get("name"))
            for component in record.components
        )
        component_line = f"\nThành phần: {component_text}" if component_text else ""
        blocks.append(
            f"[{index}] {record.title}\n"
            f"Nhãn: {record.label}; Loại: {record.type}; "
            f"Nhóm: {record.category or 'không xác định'}; "
            f"Món mới: {'có' if record.is_new else 'không'}\n"
            f"Nội dung: {record.content}{component_line}\n"
            f"Nguồn: {record.source_url}; Cập nhật: {record.updated_at or 'không rõ'}"
        )
    return "\n\n".join(blocks)


# 2.5. Điều phối hội thoại
SYSTEM_PROMPT = """Bạn là trợ lý tư vấn cho một đồ án chatbot Jollibee Việt Nam.
Trả lời thân thiện, ngắn gọn và tự nhiên bằng tiếng Việt.
Chỉ sử dụng thông tin trong NGỮ CẢNH. Không tự tạo giá, khuyến mãi, giờ mở cửa hoặc chính sách.
Khi nêu dữ kiện, gắn số nguồn dạng [1], [2]. Nếu dữ liệu không đủ, nói rõ và hướng khách đến kênh chính thức.
Không xác nhận thông tin dị ứng hoặc dinh dưỡng nếu ngữ cảnh không nêu rõ.
Chatbot chỉ tư vấn và dẫn link, không nhận đơn hàng, thanh toán hoặc dữ liệu cá nhân.
Nếu khách muốn đặt món, hướng dẫn dùng website/app Jollibee chính thức."""


@dataclass
class ChatAnswer:
    text: str
    sources: list[KnowledgeRecord]
    retrieval_mode: str
    used_model: bool


class ChatService:
    def __init__(
        self, retriever: Retriever, client: OllamaClient, top_k: int = 5
    ) -> None:
        self.retriever = retriever
        self.client = client
        self.top_k = top_k

    def respond(self, question: str, history: list[dict[str, object]]) -> ChatAnswer:
        results, mode = self.retriever.hybrid_search(question, self.client, self.top_k)
        if not results:
            return ChatAnswer(
                text=(
                    "Mình chưa tìm thấy thông tin phù hợp trong dữ liệu hiện có. "
                    "Bạn có thể hỏi lại cụ thể hơn hoặc liên hệ tổng đài Jollibee 1900-1533."
                ),
                sources=[],
                retrieval_mode=mode,
                used_model=False,
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for message in history[-6:]:
            role = str(message.get("role", ""))
            content = str(message.get("content", ""))
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        context = format_context(results)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}\n\n"
                    "Hãy trả lời dựa trên ngữ cảnh."
                ),
            }
        )
        try:
            text = self.client.chat(messages)
            return ChatAnswer(text, [result.record for result in results], mode, True)
        except OllamaError:
            return ChatAnswer(
                text=self._fallback_answer(results),
                sources=[result.record for result in results],
                retrieval_mode=mode,
                used_model=False,
            )

    @staticmethod
    def _fallback_answer(results: list[SearchResult]) -> str:
        lines = [
            "Ollama chưa sẵn sàng, nên mình hiển thị các thông tin gần nhất từ dữ liệu:"
        ]
        for index, result in enumerate(results[:4], start=1):
            record = result.record
            summary = (
                record.content
                if len(record.content) <= 300
                else record.content[:297] + "..."
            )
            lines.append(f"- **{record.title}**: {summary} [{index}]")
        lines.append(
            "\nHãy khởi động Ollama để nhận câu trả lời được diễn đạt tự nhiên hơn."
        )
        return "\n".join(lines)
