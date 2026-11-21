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
        if labels:
            scores = np.where(
                np.asarray([record.label in labels for record in self.records]),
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
        scores += exact_boost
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

    def indexed_answer(self, question: str) -> ChatAnswer | None:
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
        lines = ["Dạ, em gửi anh/chị một số thông tin để tham khảo ạ:"]
        for record in records[:4]:
            summary = (
                menu_reply(record)
                if record.label in {"dish", "combo"}
                else record.content
            )
            lines.append(f"- {summary}")
        return "\n".join(lines)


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
