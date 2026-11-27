from __future__ import annotations

"""Các thành phần dữ liệu, tìm kiếm, Ollama và hội thoại."""

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable, Iterator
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
    search_index_file: Path
    order_url: str
    retrieval_min_score: float
    ollama_keep_alive: str
    num_ctx: int
    num_predict: int


def get_settings() -> Settings:
    raw_path = Path(os.getenv("KNOWLEDGE_FILE", "data/knowledge_base.jsonl"))
    knowledge_file = raw_path if raw_path.is_absolute() else ROOT_DIR / raw_path
    raw_index_path = Path(os.getenv("SEARCH_INDEX_FILE", "data/search_index.npz"))
    search_index_file = (
        raw_index_path if raw_index_path.is_absolute() else ROOT_DIR / raw_index_path
    )
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip(
            "/"
        ),
        chat_model=os.getenv("CHAT_MODEL", "qwen3:1.7b"),
        embed_model=os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b"),
        top_k=max(1, int(os.getenv("TOP_K", "5"))),
        knowledge_file=knowledge_file,
        search_index_file=search_index_file,
        order_url=os.getenv("ORDER_URL", "https://jollibee.com.vn/"),
        retrieval_min_score=float(os.getenv("RETRIEVAL_MIN_SCORE", "0.62")),
        ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        num_ctx=max(1024, int(os.getenv("OLLAMA_NUM_CTX", "4096"))),
        num_predict=max(64, int(os.getenv("OLLAMA_NUM_PREDICT", "256"))),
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
    questions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.label:
            self.label = infer_label(self.type, self.title, self.category)
        if not self.questions:
            templates = {
                "dish": ["{name} giá bao nhiêu?", "Jollibee có món {name} không?"],
                "combo": ["{name} gồm những món gì?", "{name} giá bao nhiêu?"],
                "promotion": ["{name} áp dụng thế nào?", "{name} còn hiệu lực không?"],
                "address": ["{name} ở đâu?", "{name} mở cửa lúc nào?"],
            }
            name = self.aliases[0] if self.aliases else self.title
            self.questions = [
                q.format(name=name)
                for q in templates.get(self.label, ["Thông tin về {name} là gì?"])
            ]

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
            f"{alias_text} {component_text} {freshness} {' '.join(self.questions)} {self.content}"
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
    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embed_model: str,
        keep_alive: str = "30m",
        num_ctx: int = 4096,
        num_predict: int = 256,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.num_predict = num_predict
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

    def _chat_payload(
        self, messages: list[dict[str, str]], *, stream: bool
    ) -> dict[str, Any]:
        return {
            "model": self.chat_model,
            "messages": messages,
            "stream": stream,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.25,
                "top_p": 0.85,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }

    def chat(self, messages: list[dict[str, str]]) -> str:
        try:
            response = self.session.post(
                f"{self.base_url}/api/chat",
                json=self._chat_payload(messages, stream=False),
                timeout=(5, 180),
            )
            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "")
            if not content:
                raise OllamaError("Model không trả về nội dung")
            return str(content).strip()
        except requests.RequestException as exc:
            raise OllamaError(f"Không gọi được chat model: {exc}") from exc

    def chat_stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Trả từng phần nội dung từ Ollama; lỗi được chuyển thành OllamaError."""
        try:
            with self.session.post(
                f"{self.base_url}/api/chat",
                json=self._chat_payload(messages, stream=True),
                timeout=(5, 180),
                stream=True,
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    payload = json.loads(raw_line)
                    content = payload.get("message", {}).get("content", "")
                    if content:
                        yield str(content)
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Không gọi được chat model dạng luồng: {exc}") from exc


@dataclass(frozen=True)
class DenseIndex:
    record_ids: list[str]
    embeddings: np.ndarray
    knowledge_hash: str
    embedding_model: str


def knowledge_fingerprint(records: list[KnowledgeRecord]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(record.id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(record.search_text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_search_index(
    path: Path,
    records: list[KnowledgeRecord],
    client: OllamaClient,
    batch_size: int = 32,
) -> DenseIndex:
    if not records:
        raise ValueError("Không có bản ghi để tạo search index")
    vectors: list[list[float]] = []
    for start in range(0, len(records), batch_size):
        texts = [record.search_text for record in records[start : start + batch_size]]
        vectors.extend(client.embed(texts))
    embeddings = np.asarray(vectors, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
        raise ValueError("Embedding index không đúng kích thước")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.where(norms == 0, 1, norms)
    index = DenseIndex(
        record_ids=[record.id for record in records],
        embeddings=embeddings,
        knowledge_hash=knowledge_fingerprint(records),
        embedding_model=client.embed_model,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            version=np.asarray(1, dtype=np.int64),
            record_ids=np.asarray(index.record_ids),
            embeddings=index.embeddings,
            knowledge_hash=np.asarray(index.knowledge_hash),
            embedding_model=np.asarray(index.embedding_model),
        )
    temporary.replace(path)
    return index


def load_search_index(
    path: Path, records: list[KnowledgeRecord], embedding_model: str
) -> DenseIndex | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as payload:
            version = int(payload["version"].item())
            record_ids = [str(value) for value in payload["record_ids"].tolist()]
            embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
            knowledge_hash = str(payload["knowledge_hash"].item())
            stored_model = str(payload["embedding_model"].item())
    except (OSError, ValueError, KeyError, TypeError):
        return None
    expected_ids = [record.id for record in records]
    if (
        version != 1
        or record_ids != expected_ids
        or knowledge_hash != knowledge_fingerprint(records)
        or stored_model != embedding_model
        or embeddings.ndim != 2
        or embeddings.shape[0] != len(records)
    ):
        return None
    return DenseIndex(record_ids, embeddings, knowledge_hash, stored_model)


# 2.4. Tìm kiếm dữ liệu
@dataclass
class SearchResult:
    record: KnowledgeRecord
    score: float


class Retriever:
    def __init__(
        self, records: list[KnowledgeRecord], dense_index: DenseIndex | None = None
    ) -> None:
        self.records = records
        self.dense_index = dense_index
        self.corpus = [tokenize(record.search_text) for record in records]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None
        self.names = [
            {
                normalized
                for value in [record.title, *record.aliases]
                if (normalized := normalize_key(value))
            }
            for record in records
        ]
        self._query_vectors: OrderedDict[str, np.ndarray] = OrderedDict()

    def exact_records(self, query: str) -> list[KnowledgeRecord]:
        normalized = normalize_key(query)
        matches: list[tuple[int, KnowledgeRecord]] = []
        for record, names in zip(self.records, self.names, strict=True):
            lengths = [len(name) for name in names if name and name in normalized]
            if lengths:
                matches.append((max(lengths), record))
        return [
            record for _, record in sorted(matches, reverse=True, key=lambda x: x[0])
        ]

    @staticmethod
    def query_labels(query: str) -> set[str]:
        normalized = normalize_key(query)
        labels: set[str] = set()
        if "combo" in normalized:
            labels.add("combo")
        if "khuyen mai" in normalized or "uu dai" in normalized:
            labels.add("promotion")
        if any(term in normalized for term in ("cua hang", "chi nhanh", "dia chi")):
            labels.add("address")
        if any(
            term in normalized
            for term in ("mon an don le", "mon le", "cac mon an", "mon an don")
        ):
            labels.add("dish")
        return labels

    @staticmethod
    def menu_family(query: str) -> str:
        """Phân biệt món gà giòn/gà rán với gà sốt cay; không đoán từ 'gà' chung chung."""
        normalized = normalize_key(query)
        if "ga sot cay" in normalized:
            return "spicy"
        if "ga ran" in normalized or "ga gion" in normalized:
            return "fried"
        return ""

    @staticmethod
    def family_matches(record: KnowledgeRecord, family: str) -> bool:
        if not family:
            return True
        title = normalize_key(record.title)
        if family == "spicy":
            return "ga sot cay" in title
        # Tránh trả món gà sốt cay chỉ vì cùng chứa từ "gà".
        return ("ga gion" in title or "ga ran" in title) and "ga sot cay" not in title

    def _lexical_scores(self, query: str) -> np.ndarray:
        if not self.records or self.bm25 is None:
            return np.asarray([], dtype=float)
        query_tokens = tokenize(query)
        raw_scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=float)
        query_set = set(query_tokens)
        overlap = np.asarray(
            [len(query_set.intersection(tokens)) for tokens in self.corpus], dtype=float
        )
        scores = np.maximum(raw_scores, 0.0) + overlap
        normalized_query = normalize_key(query)
        labels = self.query_labels(query)
        family = self.menu_family(query)
        if family and not labels:
            labels.add("dish")
        if labels:
            scores = np.where(
                np.asarray([record.label in labels for record in self.records]),
                scores,
                -np.inf,
            )
        if family:
            scores = np.where(
                np.asarray([self.family_matches(record, family) for record in self.records]),
                scores,
                -np.inf,
            )
        exact_boost = np.asarray(
            [
                8.0
                if any(
                    name == normalized_query or name in normalized_query
                    for name in names
                )
                else 0.0
                for names in self.names
            ]
        )
        scores = np.where(np.isfinite(scores), scores + exact_boost, -np.inf)
        if "moi" in query_tokens or "moi nhat" in normalized_query:
            scores += np.asarray(
                [2.0 if record.is_new else 0.0 for record in self.records]
            )
        return scores

    def search(
        self, query: str, top_k: int = 5, candidate_k: int = 16
    ) -> list[SearchResult]:
        if not self.records or self.bm25 is None:
            return []
        scores = self._lexical_scores(query)
        ranked = scores.argsort()[::-1][: max(top_k, candidate_k)]
        positive = [
            SearchResult(self.records[index], float(scores[index]))
            for index in ranked
            if scores[index] > 0
        ]
        return positive[: max(top_k, candidate_k)]

    def hybrid_search(
        self,
        query: str,
        client: OllamaClient,
        top_k: int = 5,
        min_score: float = 0.62,
    ) -> tuple[list[SearchResult], str]:
        lexical_scores = self._lexical_scores(query)
        if lexical_scores.size == 0:
            return [], "Không tìm thấy tài liệu phù hợp"
        if self.dense_index is None:
            lexical = self.search(query, top_k=top_k, candidate_k=top_k)
            if not lexical:
                return [], "Không tìm thấy tài liệu phù hợp"
            max_score = max(result.score for result in lexical)
            return [
                SearchResult(result.record, result.score / max(max_score, 1e-9))
                for result in lexical[:top_k]
            ], "Tìm kiếm từ khóa"
        try:
            cache_key = normalize_key(query)
            query_vector = self._query_vectors.get(cache_key)
            if query_vector is None:
                query_vector = np.asarray(client.embed([query])[0], dtype=np.float32)
                self._query_vectors[cache_key] = query_vector
                self._query_vectors.move_to_end(cache_key)
                while len(self._query_vectors) > 128:
                    self._query_vectors.popitem(last=False)
            query_norm = float(np.linalg.norm(query_vector))
            if query_norm == 0:
                raise ValueError("Query embedding rỗng")
            semantic = self.dense_index.embeddings @ (query_vector / query_norm)
            allowed = np.isfinite(lexical_scores)
            positive_lexical = np.where(allowed, np.maximum(lexical_scores, 0), 0)
            lexical_max = float(positive_lexical.max())
            if lexical_max > 0:
                positive_lexical /= lexical_max
            combined = 0.65 * ((semantic + 1.0) / 2.0) + 0.35 * positive_lexical
            combined = np.where(allowed, combined, -np.inf)
            order = combined.argsort()[::-1][:top_k]
            results = [
                SearchResult(self.records[index], float(combined[index]))
                for index in order
                if np.isfinite(combined[index]) and combined[index] >= min_score
            ]
            if not results:
                return [], "Không đủ độ tin cậy"
            return results, "Tìm kiếm index kết hợp"
        except (OllamaError, ValueError, TypeError, IndexError):
            lexical = self.search(query, top_k=top_k, candidate_k=top_k)
            if not lexical:
                return [], "Không tìm thấy tài liệu phù hợp"
            max_score = max(result.score for result in lexical)
            return [
                SearchResult(result.record, result.score / max(max_score, 1e-9))
                for result in lexical[:top_k]
            ], "Tìm kiếm từ khóa"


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
            f"Cập nhật: {record.updated_at or 'không rõ'}"
        )
    return "\n\n".join(blocks)


# 2.5. Điều phối hội thoại
SYSTEM_PROMPT = """Bạn là trợ lý ảo tư vấn Jollibee Việt Nam.
Xưng em, gọi khách là anh/chị; trả lời tự nhiên, trực tiếp và tối đa 5 câu ngắn.
Chỉ dùng NGỮ CẢNH cho giá, món, combo, cửa hàng, khuyến mãi và chính sách.
Không nhắc website, nguồn, dữ liệu, dataset, bản ghi, model hoặc Ollama.
Không viết URL và không đề nghị đặt hàng khi khách chưa yêu cầu.
Không tự tạo thông tin. Thiếu dữ liệu thì nói chưa xác nhận được và hỏi lại ngắn gọn.
Không khẳng định khuyến mãi còn hiệu lực nếu ngữ cảnh không có thời hạn rõ ràng.
Không xác nhận dị ứng hoặc dinh dưỡng khi ngữ cảnh không nêu rõ.
Nếu khách yêu cầu đặt hàng, nói ngắn gọn rằng nút đặt món ở bên dưới."""

ORDER_INTENT_RE = re.compile(
    r"\b(dat mon|dat hang|dat giup|order|mua ngay|thanh toan|giao hang)\b",
    re.IGNORECASE,
)
ORDER_NEGATION_RE = re.compile(
    r"\b(khong|chua|dung|khong can|khong muon)\b.{0,18}"
    r"\b(dat mon|dat hang|order|mua|thanh toan)\b",
    re.IGNORECASE,
)
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)]\(https?://[^)]+\)", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
STREAM_WORD_RE = re.compile(r"(\s+)")
CONTEXT_REFERENCE_RE = re.compile(
    r"\b(mon nay|phan nay|phan do|combo nay|combo do|cai nay|no|loai do)\b"
)
DOMAIN_TERMS = (
    "jollibee",
    "jolibee",
    "mon",
    "combo",
    "ga",
    "mi y",
    "burger",
    "com",
    "kem",
    "nuoc",
    "gia",
    "khuyen mai",
    "uu dai",
    "cua hang",
    "chi nhanh",
    "dia chi",
    "dich vu",
    "sinh nhat",
    "giao hang",
    "dat hang",
    "dat mon",
    "thuc don",
    "phan an",
)


def contains_phrase(text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {text} "


def is_order_intent(question: str) -> bool:
    normalized = normalize_key(question)
    return bool(ORDER_INTENT_RE.search(normalized)) and not bool(
        ORDER_NEGATION_RE.search(normalized)
    )


def sanitize_answer(text: str) -> str:
    without_markdown_links = MARKDOWN_LINK_RE.sub(r"\1", text)
    return URL_RE.sub("", without_markdown_links).strip()


def safe_stream_chunks(chunks: Iterable[str]) -> Iterator[str]:
    """Phát theo từ, nhưng giữ URL/link đến khi đủ dữ liệu để loại bỏ."""
    pending = ""
    markdown_link = ""
    for chunk in chunks:
        pending += chunk
        parts = STREAM_WORD_RE.split(pending)
        pending = parts.pop() if parts and not pending[-1:].isspace() else ""
        for index in range(0, len(parts), 2):
            unit = parts[index]
            if index + 1 < len(parts):
                unit += parts[index + 1]
            if markdown_link:
                markdown_link += unit
                if ")" not in markdown_link:
                    continue
                unit, markdown_link = markdown_link, ""
            elif "[" in unit and ")" not in unit:
                markdown_link = unit
                continue
            whitespace = re.search(r"\s+$", unit)
            separator = whitespace.group() if whitespace else ""
            cleaned = sanitize_answer(unit)
            if cleaned:
                yield cleaned + separator
            elif separator:
                yield separator
    cleaned = sanitize_answer(markdown_link + pending)
    if cleaned:
        yield cleaned


def social_reply(question: str) -> str | None:
    normalized = normalize_key(question)
    if any(contains_phrase(normalized, term) for term in DOMAIN_TERMS):
        return None
    if re.search(r"\b(chao|hello|hi|xin chao)\b", normalized):
        return "Dạ, em chào anh/chị! Em có thể hỗ trợ gì về Jollibee ạ?"
    if re.search(r"\b(cam on|thank|thanks)\b", normalized):
        return "Dạ, em rất vui được hỗ trợ anh/chị ạ!"
    if re.search(r"\b(tam biet|bye|hen gap lai)\b", normalized):
        return "Dạ, chào anh/chị. Khi cần tư vấn Jollibee, anh/chị cứ nhắn em nhé!"
    if re.search(r"\b(toi|minh|chi|anh)\b.{0,20}\b(buon|met|khong vui)\b", normalized):
        return (
            "Dạ, em tiếc vì anh/chị đang không vui. "
            "Nếu anh/chị muốn, em có thể gợi ý một món Jollibee phù hợp để dùng nhẹ ạ."
        )
    if "nhan vien that" in normalized or "ai vay" in normalized:
        return "Dạ, em là trợ lý ảo hỗ trợ tư vấn món ăn và dịch vụ Jollibee ạ."
    return None


# Dùng để tạo lại persona_dialogues.jsonl; router runtime dùng social_reply.
STYLE_DIALOGUES = [
    ("Chào em", "Dạ, em chào anh/chị! Em có thể hỗ trợ gì về Jollibee ạ?"),
    ("Cảm ơn em", "Dạ, em rất vui được hỗ trợ anh/chị ạ!"),
    ("Trong combo có gì?", "Dạ, anh/chị muốn xem thành phần của combo nào ạ?"),
    (
        "Có khuyến mãi nào đang áp dụng?",
        "Dạ, em chưa xác nhận được ưu đãi nào còn hiệu lực ạ. Anh/chị muốn hỏi chương trình cụ thể nào?",
    ),
    (
        "Đặt giúp chị một phần nhé",
        "Dạ, em hỗ trợ tư vấn món nhưng chưa thể tạo đơn. Nút đặt món ở bên dưới ạ.",
    ),
    (
        "Em là nhân viên thật à?",
        "Dạ, em là trợ lý ảo hỗ trợ tư vấn món ăn và dịch vụ Jollibee ạ.",
    ),
    (
        "Món này có chắc không gây dị ứng không?",
        "Dạ, em chưa xác nhận được thành phần gây dị ứng của món này ạ.",
    ),
]


def menu_reply(record: KnowledgeRecord) -> str:
    name = record.aliases[0] if record.aliases else record.title
    price = (
        f" có giá tham khảo {record.price_vnd:,} đồng"
        if record.price_vnd is not None
        else ""
    )
    text = f"Dạ, {name}{price} ạ."
    if record.label == "combo" and record.components:
        items = [
            clean_text(c.get("raw_text") or c.get("name")) for c in record.components
        ]
        text += " Phần ăn gồm: " + "; ".join(items) + "."
    return text


@dataclass
class ChatAnswer:
    text: str
    sources: list[KnowledgeRecord]
    retrieval_mode: str
    used_model: bool
    action: str = "none"
    route: str = "rag"
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class PreparedTurn:
    immediate: ChatAnswer | None
    messages: list[dict[str, str]]
    sources: list[KnowledgeRecord]
    retrieval_mode: str
    action: str
    route: str
    retrieval_ms: float


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        client: OllamaClient,
        top_k: int = 5,
        min_score: float = 0.62,
    ) -> None:
        self.retriever = retriever
        self.client = client
        self.top_k = top_k
        self.min_score = min_score

    def _source_from_history(
        self, question: str, history: list[dict[str, object]]
    ) -> KnowledgeRecord | None:
        if not CONTEXT_REFERENCE_RE.search(normalize_key(question)):
            return None
        by_id = {record.id: record for record in self.retriever.records}
        for message in reversed(history):
            source_ids = message.get("source_ids", [])
            if isinstance(source_ids, list):
                for source_id in source_ids:
                    record = by_id.get(str(source_id))
                    if record is not None:
                        return record
        return None

    def _direct_record_answer(
        self, question: str, contextual_record: KnowledgeRecord | None
    ) -> ChatAnswer | None:
        normalized = normalize_key(question)
        matches = [contextual_record] if contextual_record is not None else []
        if not matches:
            matches = self.retriever.exact_records(question)
        if not matches:
            return None
        best = matches[0]
        same_name_matches = [
            record
            for record in matches
            if normalize_key(record.title) in normalized
            or any(normalize_key(alias) in normalized for alias in record.aliases)
        ]
        if contextual_record is None and len(same_name_matches) > 1:
            return None
        if any(term in normalized for term in ("gia", "bao nhieu")):
            if best.price_vnd is None:
                return None
            return ChatAnswer(
                menu_reply(best),
                [best],
                "Tra cứu trực tiếp",
                False,
                route="direct_lookup",
            )
        if best.label == "combo" and any(
            term in normalized for term in ("gom", "co gi", "thanh phan", "phan do")
        ):
            return ChatAnswer(
                menu_reply(best),
                [best],
                "Tra cứu trực tiếp",
                False,
                route="direct_lookup",
            )
        return None

    def prepare(self, question: str, history: list[dict[str, object]]) -> PreparedTurn:
        started = time.perf_counter()
        order_requested = is_order_intent(question)
        action = "order" if order_requested else "none"
        social = social_reply(question)
        if social is not None:
            answer = ChatAnswer(
                social,
                [],
                "Phản hồi tức thời",
                False,
                action,
                "social",
                {"total": (time.perf_counter() - started) * 1000},
            )
            return PreparedTurn(
                answer, [], [], answer.retrieval_mode, action, "social", 0
            )

        if ORDER_NEGATION_RE.search(normalize_key(question)):
            answer = ChatAnswer(
                "Dạ, em hiểu rồi ạ. Em sẽ chỉ hỗ trợ thông tin khi anh/chị cần.",
                [],
                "Phản hồi tức thời",
                False,
                route="social",
                timings_ms={"total": (time.perf_counter() - started) * 1000},
            )
            return PreparedTurn(
                answer,
                [],
                [],
                answer.retrieval_mode,
                "none",
                "social",
                0,
            )

        if order_requested and not self.retriever.exact_records(question):
            answer = ChatAnswer(
                "Dạ, em hỗ trợ tư vấn món nhưng chưa thể tạo đơn. Nút đặt món ở bên dưới ạ.",
                [],
                "Phản hồi tức thời",
                False,
                action,
                "order",
                {"total": (time.perf_counter() - started) * 1000},
            )
            return PreparedTurn(
                answer, [], [], answer.retrieval_mode, action, "order", 0
            )

        special = (self.full_menu_answer(question)
                   or self.special_intent_answer(question, history)
                   or self.budget_answer(question))
        if special is not None:
            special.action = action
            special.timings_ms["total"] = (time.perf_counter() - started) * 1000
            return PreparedTurn(special, [], special.sources, special.retrieval_mode,
                                action, special.route, 0)

        contextual_record = self._source_from_history(question, history)
        direct = self._direct_record_answer(question, contextual_record)
        if direct is not None:
            direct.action = action
            direct.timings_ms["total"] = (time.perf_counter() - started) * 1000
            return PreparedTurn(
                direct,
                [],
                direct.sources,
                direct.retrieval_mode,
                action,
                direct.route,
                0,
            )

        indexed = self.indexed_answer(question)
        if indexed is not None:
            indexed.action = action
            indexed.timings_ms["total"] = (time.perf_counter() - started) * 1000
            return PreparedTurn(
                indexed,
                [],
                indexed.sources,
                indexed.retrieval_mode,
                action,
                "indexed",
                0,
            )

        normalized = normalize_key(question)
        has_scope = any(contains_phrase(normalized, term) for term in DOMAIN_TERMS)
        if contextual_record is None and not has_scope and not order_requested:
            answer = ChatAnswer(
                "Dạ, em chỉ hỗ trợ trò chuyện và tư vấn các nội dung liên quan đến Jollibee ạ.",
                [],
                "Ngoài phạm vi",
                False,
                route="out_of_scope",
                timings_ms={"total": (time.perf_counter() - started) * 1000},
            )
            return PreparedTurn(
                answer,
                [],
                [],
                answer.retrieval_mode,
                "none",
                answer.route,
                0,
            )

        retrieval_query = (
            f"{question} {contextual_record.title}"
            if contextual_record is not None
            else question
        )
        retrieval_started = time.perf_counter()
        results, mode = self.retriever.hybrid_search(
            retrieval_query, self.client, self.top_k, self.min_score
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        if contextual_record is not None and all(
            result.record.id != contextual_record.id for result in results
        ):
            results.insert(0, SearchResult(contextual_record, 1.0))
            results = results[: self.top_k]
        if not results:
            answer = ChatAnswer(
                "Dạ, em chưa xác nhận được thông tin này ạ. Anh/chị nói rõ tên món, combo hoặc dịch vụ cần hỏi giúp em nhé.",
                [],
                mode,
                False,
                action,
                "no_evidence",
                {
                    "retrieval": retrieval_ms,
                    "total": (time.perf_counter() - started) * 1000,
                },
            )
            return PreparedTurn(
                answer,
                [],
                [],
                mode,
                action,
                answer.route,
                retrieval_ms,
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for message in history[-4:]:
            role = str(message.get("role", ""))
            content = str(message.get("content", ""))
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"NGỮ CẢNH:\n{format_context(results[:4])}\n\nCÂU HỎI: {question}\n"
                    "Trả lời đúng câu hỏi, không thêm lời mời hoặc đường dẫn."
                    + (
                        " Khách muốn đặt hàng; hãy nói nút đặt món ở bên dưới."
                        if order_requested
                        else ""
                    )
                ),
            }
        )
        return PreparedTurn(
            None,
            messages,
            [result.record for result in results],
            mode,
            action,
            "rag",
            retrieval_ms,
        )

    def respond(self, question: str, history: list[dict[str, object]]) -> ChatAnswer:
        started = time.perf_counter()
        prepared = self.prepare(question, history)
        if prepared.immediate is not None:
            return prepared.immediate
        try:
            generation_started = time.perf_counter()
            text = sanitize_answer(self.client.chat(prepared.messages))
            return ChatAnswer(
                text,
                prepared.sources,
                prepared.retrieval_mode,
                True,
                prepared.action,
                prepared.route,
                {
                    "retrieval": prepared.retrieval_ms,
                    "generation": (time.perf_counter() - generation_started) * 1000,
                    "total": (time.perf_counter() - started) * 1000,
                },
            )
        except OllamaError:
            return ChatAnswer(
                text=self._fallback_answer(prepared.sources),
                sources=prepared.sources,
                retrieval_mode="Phản hồi dự phòng",
                used_model=False,
                action=prepared.action,
                route="fallback",
                timings_ms={
                    "retrieval": prepared.retrieval_ms,
                    "total": (time.perf_counter() - started) * 1000,
                },
            )

    def stream_prepared(self, prepared: PreparedTurn) -> Iterator[str]:
        if prepared.immediate is not None:
            yield prepared.immediate.text
            return
        emitted = False
        try:
            for chunk in safe_stream_chunks(self.client.chat_stream(prepared.messages)):
                emitted = True
                yield chunk
        except OllamaError:
            if not emitted:
                yield self._fallback_answer(prepared.sources)

    @staticmethod
    def _quick_answer(text: str, records: list[KnowledgeRecord] | None = None) -> ChatAnswer:
        return ChatAnswer(text, records or [], "Tra cứu theo ý định", False, route="direct_lookup")

    @staticmethod
    def _vnd(record: KnowledgeRecord) -> str:
        return f" — {record.price_vnd:,} VNĐ" if record.price_vnd is not None else " — chưa có giá"

    @staticmethod
    def _dedup_menu(records: list[KnowledgeRecord]) -> list[KnowledgeRecord]:
        unique: list[KnowledgeRecord] = []
        seen: set[tuple[str, int | None]] = set()
        for record in records:
            key = (normalize_key(record.title), record.price_vnd)
            if key not in seen:
                unique.append(record)
                seen.add(key)
        return unique

    def full_menu_answer(self, question: str) -> ChatAnswer | None:
        """Yêu cầu toàn bộ thực đơn phải được xử lý TRƯỚC bộ lọc món gà/combo."""
        query = normalize_key(question)
        full = any(contains_phrase(query, term) for term in (
            "tat ca", "toan bo", "day du", "khong bo sot", "full menu",
            "tat tan tat", "liet ke het", "liet ke toan bo", "liet ke tat ca",
        ))
        wants_menu = any(contains_phrase(query, term) for term in (
            "menu", "thuc don", "mon", "mon an", "combo", "danh sach",
        ))
        if not (full and wants_menu):
            return None
        records = self._dedup_menu([
            record for record in self.retriever.records
            if record.type == "menu" and record.label in {"dish", "combo"}
        ])
        if not records:
            return self._quick_answer("Dạ, hiện em chưa có dữ liệu thực đơn để liệt kê ạ.")

        def dish_category(record: KnowledgeRecord) -> str:
            name = normalize_key(record.title)
            cat = normalize_key(record.category)
            if "ga sot cay" in name or "ga sot cay" in cat:
                return "Gà sốt cay"
            if "ga gion" in name or "ga ran" in name or "ga gion" in cat:
                return "Gà rán/giòn"
            if "mi y" in name or "my y" in name or "mi y" in cat:
                return "Mì Ý"
            if "com" in name or "com" in cat:
                return "Cơm"
            if "burger" in name or "burger" in cat:
                return "Burger"
            if any(x in name or x in cat for x in ("kem", "sundae", "banh", "trang mieng")):
                return "Tráng miệng"
            if any(x in name or x in cat for x in ("khoai", "sup", "phan an phu", "an kem")):
                return "Món ăn kèm"
            if any(x in name or x in cat for x in ("nuoc", "tra ", "thuc uong", "pepsi", "7up")):
                return "Thức uống"
            return "Món khác"

        group_names = ["Gà rán/giòn", "Gà sốt cay", "Mì Ý", "Cơm", "Burger", "Món ăn kèm", "Tráng miệng", "Thức uống", "Món khác", "Combo"]
        grouped: dict[str, list[KnowledgeRecord]] = {name: [] for name in group_names}
        for record in records:
            grouped["Combo" if record.label == "combo" else dish_category(record)].append(record)
        lines = [f"Dạ, em tìm được **{len(records)} mục thực đơn** trong cơ sở dữ liệu của nhóm, gồm **{sum(r.label == 'dish' for r in records)} món lẻ** và **{sum(r.label == 'combo' for r in records)} combo**. Đây là toàn bộ các mục có trong file dữ liệu (không phải cam kết thực đơn hiện hành):"]
        for category in group_names:
            members = grouped[category]
            if members:
                lines.append(f"\n**{category} ({len(members)} mục)**")
                for i, record in enumerate(members, 1):
                    lines.append(f"{i}. {record.title}{self._vnd(record)}")
        lines.append("\n*Giá tham khảo từ dữ liệu của nhóm, có thể khác giá tại cửa hàng.*")
        return self._quick_answer("\n".join(lines), records)

    def promotion_answer(self, question: str) -> ChatAnswer:
        """Tra cứu dữ liệu ưu đãi có thời gian riêng, không lấy bài giới thiệu món làm khuyến mãi.

        Quy tắc an toàn: chỉ khẳng định đang diễn ra khi có ngày bắt đầu VÀ kết thúc,
        ngày hiện tại nằm trong khoảng đó, và nguồn được đánh dấu đã xác minh.
        Ngày đăng bài KHÔNG được xem như ngày bắt đầu hiệu lực.
        """
        from datetime import date
        path = ROOT_DIR / "data" / "promotions.jsonl"
        rows = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and item.get("title") and item.get("source_url"):
                        rows.append(item)
                except json.JSONDecodeError:
                    continue
        today = date.today()
        active, expired, unknown = [], [], []
        for item in rows:
            start, end = item.get("start_date", ""), item.get("end_date", "")
            verified = item.get("verified_dates") is True
            try:
                start_date = date.fromisoformat(start) if start else None
                end_date = date.fromisoformat(end) if end else None
            except ValueError:
                start_date = end_date = None
            # Có ngày kết thúc trong quá khứ => hết hạn, dù thiếu ngày bắt đầu.
            if end_date is not None and today > end_date:
                expired.append(item)
            elif verified and start_date is not None and end_date is not None and start_date <= today <= end_date:
                active.append(item)
            else:
                unknown.append(item)
        query = normalize_key(question)
        wants_expired = any(contains_phrase(query, term) for term in ("het han", "da qua", "khuyen mai cu", "truoc day"))
        if wants_expired:
            if not expired:
                return self._quick_answer(
                    "Dạ, dữ liệu hiện chưa có ưu đãi nào **được xác nhận đã hết hạn** ạ. "
                    "Các bài đăng cũ không nhất thiết đã hết hạn nếu thiếu ngày kết thúc."
                )
            lines = ["Dạ, đây là các chương trình **đã hết hạn theo ngày kết thúc được ghi nhận**:"]
            for item in expired[:8]:
                lines.append(f"- **{item['title']}** — kết thúc {item['end_date']}. Nguồn: {item['source_url']}")
            return self._quick_answer("\n".join(lines))
        if active:
            lines = [f"Dạ, dữ liệu có {len(active)} ưu đãi **có thời hạn đã xác minh và đang trong thời gian áp dụng** (ngày {today.strftime('%d/%m/%Y')}):"]
            for item in active[:8]:
                lines.append(f"- **{item['title']}** — {item.get('description','')} (từ {item['start_date']} đến {item['end_date']}). Nguồn: {item['source_url']}")
            lines.append("*Vui lòng kiểm tra điều kiện, chi nhánh và tình trạng áp dụng trực tiếp trước khi đặt.*")
            return self._quick_answer("\n".join(lines))
        lines = [
            f"Dạ, em **chưa xác minh được ưu đãi nào đang có hiệu lực hôm nay ({today.strftime('%d/%m/%Y')})** ạ."
        ]
        if unknown:
            lines.append("Em tìm thấy bài đăng về ưu đãi, nhưng **chưa có đủ ngày bắt đầu/kết thúc** để xác nhận còn áp dụng:")
            for item in unknown[:5]:
                posted = f" (đăng {item['published_at']})" if item.get('published_at') else ""
                lines.append(f"- **{item['title']}**{posted}. Nguồn: {item['source_url']}")
        lines.append("Anh/chị có thể kiểm tra chương trình hiện hành tại https://jollibee.com.vn/khuyen-mai hoặc ứng dụng Jollibee ạ.")
        return self._quick_answer("\n".join(lines))

    def special_intent_answer(self, question: str, history: list[dict[str, object]]) -> ChatAnswer | None:
        """Các ý định cần bằng chứng hoặc phải hỏi làm rõ, tránh fallback sai chủ đề."""
        q = normalize_key(question)
        # Câu hỏi ngoài phạm vi rõ ràng, không chạy tra cứu FAQ không liên quan.
        if any(contains_phrase(q, x) for x in (
            "dien thoai", "laptop", "may tinh", "xe may", "o to", "tivi", "quan ao",
        )) and any(contains_phrase(q, x) for x in ("ban", "co ban", "mua", "gia")):
            return self._quick_answer(
                "Dạ, Jollibee kinh doanh thức ăn nhanh; em không có thông tin Jollibee bán sản phẩm đó ạ. "
                "Em có thể hỗ trợ thực đơn, combo, giá tham khảo và dịch vụ Jollibee."
            )
        if any(contains_phrase(q, x) for x in (
            "mo cua", "dong cua", "gio hoat dong", "may gio mo", "may gio dong",
        )):
            return self._quick_answer(
                "Dạ, giờ mở cửa có thể khác nhau theo từng chi nhánh Jollibee ạ. "
                "Anh/chị muốn hỏi cửa hàng ở khu vực hoặc địa chỉ nào? "
                "Em sẽ kiểm tra theo dữ liệu có sẵn; nếu chưa có giờ cụ thể, em sẽ nói rõ ạ."
            )
        if "sinh nhat" in q and any(x in q for x in ("to chuc", "dat tiec", "co", "dich vu", "tiec")):
            support = [r for r in self.retriever.records if r.type in {"service", "promotion"} and "sinh nhat" in normalize_key(r.title + " " + r.content)]
            return self._quick_answer(
                "Dạ, Jollibee có thông tin về **dịch vụ tổ chức tiệc sinh nhật** trong dữ liệu tham khảo ạ. "
                "Anh/chị muốn tìm hiểu cách đặt tiệc, gói tiệc hay chi phí? "
                "Em chưa có đủ thông tin xác thực giá và điều kiện áp dụng tại từng cửa hàng.",
                support[:2],
            )
        if any(contains_phrase(q, x) for x in ("khuyen mai", "uu dai", "giam gia", "deal hoi")):
            return self.promotion_answer(question)
        # Câu tham chiếu ngữ cảnh đã xác định từ lượt hỏi trước (kể cả khi nguồn là nhiều bản ghi).
        if any(contains_phrase(q, x) for x in ("mon do", "mon nay", "phan do", "phan nay", "no gom", "no co gi")):
            if any(x in q for x in ("gom", "thanh phan", "co gi", "bao gom")):
                for msg in reversed(history):
                    if msg.get("role") != "user":
                        continue
                    previous = normalize_key(str(msg.get("content", "")))
                    if "ga gion vui ve" in previous or "ga ran" in previous:
                        matches = [r for r in self.retriever.records if r.label == "dish" and "mieng ga gion vui ve" in normalize_key(r.title)]
                        return self._quick_answer(
                            "Dạ, anh/chị đang hỏi về **Gà Giòn Vui Vẻ** phải không ạ? "
                            "Theo dữ liệu, có các phần 1, 2, 4 hoặc 6 miếng gà giòn kèm tương chua ngọt tương ứng. "
                            "Anh/chị muốn xem phần mấy miếng ạ?", matches[:4],
                        )
                    if "combo" in previous:
                        return self._quick_answer(
                            "Dạ, anh/chị đang hỏi thành phần combo vừa nhắc đến phải không ạ? "
                            "Anh/chị cho em biết **tên combo** để em tra chính xác ạ."
                        )
                    break
                return self._quick_answer("Dạ, anh/chị muốn hỏi thành phần của món nào ạ? Anh/chị cho em biết tên món để em tra chính xác nhé.")
        return None

    def budget_answer(self, question: str) -> ChatAnswer | None:
        q = normalize_key(question)
        # Hỗ trợ "dưới 100.000 đồng", "không quá 80k", "tầm 50k".
        if not any(x in q for x in ("duoi", "khong qua", "toi da", "trong tam", "tam", "ngan sach")):
            return None
        if not any(x in q for x in ("gia", "dong", "vnd", "k", "ngan sach", "mon", "combo")):
            return None
        match = re.search(r"(\d{1,3})(?:[ .](\d{3}))?\s*(?:vnd|dong|k|nghin|ngan)?", q)
        if not match:
            return None
        amount = int(match.group(1))
        if match.group(2):
            amount = amount * 1000 + int(match.group(2))
        elif amount < 1000:
            amount *= 1000
        if amount <= 0 or amount > 5000000:
            return None
        strictly_below = "duoi" in q
        matches = [r for r in self.retriever.records if r.label in {"dish", "combo"} and r.price_vnd is not None and (r.price_vnd < amount if strictly_below else r.price_vnd <= amount)]
        matches = self._dedup_menu(matches)
        # Ưu tiên món ăn hoàn chỉnh và combo thay vì cơm trắng hoặc nước lẻ.
        def rank(r: KnowledgeRecord) -> tuple[int, int, str]:
            n = normalize_key(r.title)
            basic = any(x in n for x in ("com trang", "tuong", "nuoc ngot", "pepsi", "7up"))
            return (1 if basic else 0, 0 if r.label == "combo" else 1, n)
        matches.sort(key=rank)
        if not matches:
            return self._quick_answer(f"Dạ, em chưa tìm được món có giá {'dưới' if strictly_below else 'không quá'} {amount:,} VNĐ trong dữ liệu tham khảo ạ.")
        chosen = matches[:6]
        lines = [f"Dạ, đây là một số món/ combo {'dưới' if strictly_below else 'không quá'} **{amount:,} VNĐ** trong dữ liệu tham khảo:"]
        lines += [f"- {r.title}{self._vnd(r)}" for r in chosen]
        lines.append("\nAnh/chị thích gà, mì Ý hay combo hơn ạ?")
        return self._quick_answer("\n".join(lines), chosen)

    def chicken_answer(self, question: str) -> ChatAnswer | None:
        """Trả danh sách món gà đúng loại từ dữ liệu, kể cả khi Ollama đang tắt."""
        query = normalize_key(question)
        family = self.retriever.menu_family(question)
        if not family:
            return None
        is_combo = "combo" in query
        intended_label = "combo" if is_combo else "dish"
        matches = [
            record for record in self.retriever.records
            if record.label == intended_label
            and self.retriever.family_matches(record, family)
        ]
        # Với câu hỏi gà rán/gà sốt cay (không phải cơm hoặc burger), ưu tiên phần gà.
        if not is_combo and not any(term in query for term in ("com", "burger")):
            standalone = [
                record for record in matches
                if not any(term in normalize_key(record.title) for term in ("com", "burger"))
            ]
            if standalone:
                matches = standalone
        if not matches:
            return ChatAnswer(
                "Dạ, em chưa tìm được món phù hợp chính xác trong dữ liệu tham khảo ạ.",
                [], "Tra cứu món gà", False, route="no_evidence",
            )
        # Khi hỏi combo gà giòn chung, ưu tiên phần có miếng gà hơn burger/cơm.
        matches.sort(
            key=lambda r: (
                is_combo and not any(
                    term in normalize_key(r.title) for term in ("mieng ga", "ga gion vui ve")
                ),
                r.price_vnd is None,
                r.price_vnd or 0,
                len(r.title),
            )
        )
        chosen: list[KnowledgeRecord] = []
        seen: set[tuple[str, int | None]] = set()
        for record in matches:
            key = (normalize_key(record.title), record.price_vnd)
            if key not in seen:
                chosen.append(record)
                seen.add(key)
            if len(chosen) == 5:
                break
        label = "combo" if is_combo else "món"
        style = "gà sốt cay" if family == "spicy" else "gà rán/giòn"
        lines = [f"Dạ, em tìm thấy một số {label} {style} trong dữ liệu tham khảo:"]
        for record in chosen:
            price = f" — {record.price_vnd:,} VNĐ" if record.price_vnd is not None else ""
            display_name = re.sub(r"\bMiềng\b", "Miếng", record.title)
            lines.append(f"- {display_name}{price}")
        lines.append("\nAnh/chị muốn xem chi tiết món nào ạ?")
        return ChatAnswer(
            "\n".join(lines), chosen, "Tra cứu món gà theo loại", False,
            route="direct_lookup",
        )

    def general_menu_answer(self, question: str) -> ChatAnswer | None:
        """Phân luồng yêu cầu xem thực đơn chung tới bản ghi món ăn, không tìm FAQ."""
        query = normalize_key(question)
        broad_patterns = (
            "co nhung mon gi", "co nhung mon nao", "co mon gi",
            "ban nhung mon gi", "ban nhung mon nao", "ban mon gi",
            "co gi de an", "cho xem thuc don", "xem thuc don",
            "thuc don jollibee", "menu jollibee", "menu co gi",
            "thuc don co gi", "danh sach mon an", "cac mon an jollibee",
        )
        if not any(contains_phrase(query, pattern) for pattern in broad_patterns):
            return None
        # Không đánh đồng câu hỏi món cụ thể với yêu cầu danh sách chung.
        if any(contains_phrase(query, term) for term in (
            "ga ran", "ga gion", "ga sot cay", "combo", "burger", "mi y",
            "kem", "khoai tay", "duoi", "gia bao nhieu", "bao nhieu tien",
        )):
            return None
        dishes = [record for record in self.retriever.records if record.label == "dish"]
        if not dishes:
            return ChatAnswer(
                "Dạ, hiện em chưa có danh sách thực đơn để xác nhận ạ.",
                [], "Tra cứu thực đơn", False, route="no_evidence",
            )
        # Nhóm theo tên món; lấy ví dụ có giá từ chính dữ liệu JSONL.
        groups = (
            ("Gà giòn", ("ga gion", "mieng ga")),
            ("Gà sốt cay", ("ga sot cay",)),
            ("Mì Ý", ("mi y",)),
            ("Cơm", ("com",)),
            ("Burger", ("burger",)),
            ("Món ăn kèm", ("khoai tay",)),
            ("Tráng miệng", ("kem", "sundae", "banh")),
        )
        selected: list[KnowledgeRecord] = []
        used: set[str] = set()
        lines = ["Dạ, thực đơn Jollibee trong dữ liệu tham khảo có các nhóm món như sau:"]
        for heading, phrases in groups:
            candidates = [
                record for record in dishes
                if record.id not in used
                and any(term in normalize_key(record.title) for term in phrases)
                and not (heading == "Gà giòn" and "sot cay" in normalize_key(record.title))
            ]
            # Ưu tiên món riêng lẻ ngắn tên và có giá, tránh liệt kê combo lẫn vào.
            candidates.sort(key=lambda r: (
                r.price_vnd is None,
                (" + " in r.title),
                len(r.title),
                r.price_vnd if r.price_vnd is not None else 9999999,
            ))
            if not candidates:
                continue
            record = candidates[0]
            used.add(record.id)
            selected.append(record)
            price = f" – {record.price_vnd:,} VNĐ" if record.price_vnd is not None else ""
            title = re.sub(r"\bMiềng\b", "Miếng", record.title)
            lines.append(f"- **{heading}:** {title}{price}")
        lines.append("\nAnh/chị muốn xem nhóm món nào hoặc các combo ạ?")
        return ChatAnswer(
            "\n".join(lines), selected, "Tra cứu thực đơn", False,
            route="direct_lookup",
        )

    def indexed_answer(self, question: str) -> ChatAnswer | None:
        chicken = self.chicken_answer(question)
        if chicken is not None:
            return chicken
        general_menu = self.general_menu_answer(question)
        if general_menu is not None:
            return general_menu
        query = normalize_key(question)
        label = ""
        details = False
        if "khuyen mai" in query:
            label = "promotion"
        elif "combo" in query:
            label = "combo"
            details = any(
                term in query for term in ("gom", "trong", "co gi", "thanh phan")
            )
        elif any(
            term in query
            for term in ("mon an don le", "mon le", "cac mon an", "mon an don")
        ):
            label = "dish"
        if not label:
            return None
        records = [r for r in self.retriever.records if r.label == label]
        if label == "combo":
            matches = [
                r
                for r in records
                if any(
                    normalize_key(name) in query
                    for name in [r.title, *r.aliases]
                    if normalize_key(name)
                )
            ]
            if matches:
                records = matches
                details = True
            elif details:
                return ChatAnswer(
                    "Dạ, anh/chị muốn xem thành phần của combo nào ạ?",
                    [],
                    "Tra cứu combo",
                    False,
                )
            elif not any(
                term in query
                for term in ("cac combo", "combo nao", "nhung combo", "danh sach combo")
            ):
                return None
        if not records:
            return ChatAnswer(
                "Dạ, em chưa xác nhận được thông tin này ạ.",
                [],
                "Tra cứu theo nhãn",
                False,
            )
        lines = []
        if label == "promotion":
            lines.append(
                "Dạ, em chưa xác nhận được thời hạn và đầy đủ điều kiện áp dụng của các chương trình dưới đây ạ."
            )
        else:
            lines.append(
                f"Dạ, em gửi anh/chị danh sách {'món lẻ' if label == 'dish' else 'combo'} cùng giá tham khảo ạ:"
            )
        if label == "combo" and not details and len(records) > 7:
            records = self._dedup_menu(records)[:7]
            lines.append("*Em hiển thị 7 combo đầu tiên. Anh/chị có thể hỏi toàn bộ thực đơn để xem đầy đủ.*")
        for index, record in enumerate(records, 1):
            price = (
                f" — {record.price_vnd:,} VNĐ" if record.price_vnd is not None else ""
            )
            lines.append(f"- **{record.title}**{price}")
            if details:
                for component in record.components:
                    lines.append(
                        f"  - {component.get('quantity', '')} {component.get('name', '')} {component.get('size', '')}".rstrip()
                    )
                if not record.components:
                    lines.append("  - Chưa có thông tin thành phần.")
        return ChatAnswer(
            "\n".join(lines), records, f"Tra cứu theo nhãn {label}", False
        )

    @staticmethod
    def _fallback_answer(records: list[KnowledgeRecord]) -> str:
        """Fallback an toàn: không đổ nguyên văn HTML/FAQ dài ra giao diện."""
        if not records:
            return "Dạ, em chưa tìm được thông tin phù hợp. Anh/chị vui lòng nói rõ món hoặc dịch vụ cần hỏi ạ."
        menu_records = [r for r in records if r.label in {"dish", "combo"}]
        if menu_records:
            names: set[str] = set()
            lines = ["Dạ, em tìm được một số món để anh/chị tham khảo ạ:"]
            for record in menu_records[:3]:
                name = record.aliases[0] if record.aliases else record.title
                key = normalize_key(name)
                if key in names:
                    continue
                names.add(key)
                price = f" — {record.price_vnd:,} VNĐ" if record.price_vnd is not None else ""
                lines.append(f"- {name}{price}")
            lines.append("\nAnh/chị muốn tìm hiểu món nào cụ thể ạ?")
            return "\n".join(lines)
        # Không hiển thị nguyên content: có thể chứa văn bản điều hướng website.
        # Với dịch vụ/khuyến mãi/FAQ, chỉ nêu tên chủ đề và hỏi khách xác nhận.
        titles = []
        for record in records[:3]:
            title = clean_text(record.title)
            if title and "social login" not in title.casefold() and title not in titles:
                titles.append(title)
        if titles:
            return (
                "Dạ, em tìm thấy thông tin liên quan đến: "
                + "; ".join(titles)
                + ". Anh/chị muốn hỏi cụ thể mục nào ạ?"
            )
        return "Dạ, em chưa xác nhận được thông tin chính xác. Anh/chị hỏi rõ hơn giúp em nhé."


def main() -> None:
    parser = argparse.ArgumentParser(description="Quản lý search index cho chatbot")
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Tạo lại embedding index từ knowledge_base.jsonl",
    )
    args = parser.parse_args()
    if not args.build_index:
        parser.error("Hãy dùng --build-index")
    settings = get_settings()
    records = load_records(settings.knowledge_file)
    client = OllamaClient(
        settings.ollama_base_url,
        settings.chat_model,
        settings.embed_model,
        settings.ollama_keep_alive,
        settings.num_ctx,
        settings.num_predict,
    )
    healthy, detail = client.health()
    if not healthy:
        raise OllamaError(f"Ollama chưa sẵn sàng: {detail}")
    index = build_search_index(settings.search_index_file, records, client)
    print(
        json.dumps(
            {
                "output": str(settings.search_index_file),
                "records": len(index.record_ids),
                "dimensions": int(index.embeddings.shape[1]),
                "embedding_model": index.embedding_model,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
