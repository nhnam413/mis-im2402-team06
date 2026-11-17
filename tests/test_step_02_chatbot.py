from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.step_02_chatbot import (
    KnowledgeRecord,
    Retriever,
    load_records,
    save_records,
    tokenize,
)


def _record(identifier: str, title: str, content: str) -> KnowledgeRecord:
    return KnowledgeRecord(
        id=identifier,
        type="menu",
        title=title,
        content=content,
        source_url=f"https://example.test/{identifier}",
    )


def test_jsonl_round_trip_is_single_file(tmp_path: Path) -> None:
    output = tmp_path / "knowledge_base.jsonl"
    record = _record("menu-1", "Mì Ý Jolly", "Giá bán 35.000 VNĐ")
    record.price_vnd = 35000

    save_records(output, [record])
    loaded = load_records(output)

    assert len(list(tmp_path.iterdir())) == 1
    assert loaded[0].price_vnd == 35000


def test_legacy_record_gets_backward_compatible_label(tmp_path: Path) -> None:
    output = tmp_path / "legacy.jsonl"
    output.write_text(
        '{"id":"store-1","type":"store","title":"Jollibee A",'
        '"content":"Địa chỉ A","source_url":"https://example.test/store"}\n',
        encoding="utf-8",
    )
    assert load_records(output)[0].label == "address"


def test_vietnamese_tokenization_supports_accentless_queries() -> None:
    tokens = tokenize("Mì Ý và Gà Giòn")
    assert "mi" in tokens
    assert "ga" in tokens


def test_bm25_finds_relevant_menu_item() -> None:
    retriever = Retriever(
        [
            _record("1", "Mì Ý Jolly", "Mì Ý Jolly vừa giá 35.000 VNĐ"),
            _record("2", "Kem vani", "Kem vani cúp giá 5.000 VNĐ"),
        ]
    )

    results = retriever.search("mi y jolly gia bao nhieu", top_k=1)

    assert results
    assert results[0].record.title == "Mì Ý Jolly"


def test_search_prioritizes_new_combo() -> None:
    old_combo = _record("old", "Combo gia đình", "Combo gà và mì")
    old_combo.label = "combo"
    new_combo = _record("new", "Combo burger mới", "Combo burger và nước")
    new_combo.label = "combo"
    new_combo.is_new = True
    retriever = Retriever([old_combo, new_combo])

    results = retriever.search("combo mới nhất", top_k=1)

    assert results[0].record.id == "new"


def test_app_starts_without_ollama() -> None:
    app = AppTest.from_file("../step_03_streamlit_app.py", default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "Jollibee tư vấn"
    assert app.chat_input
