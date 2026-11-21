from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.step_02_chatbot import (
    ChatService,
    KnowledgeRecord,
    OllamaClient,
    Retriever,
    build_search_index,
    is_order_intent,
    load_records,
    load_search_index,
    normalize_key,
    safe_stream_chunks,
    sanitize_answer,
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


def test_search_index_reuses_document_embeddings(tmp_path: Path) -> None:
    class FakeClient(OllamaClient):
        def __init__(self) -> None:
            self.embed_model = "fake-embedding"
            self.calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(texts)
            return [
                [1.0, 0.0] if "mi" in normalize_key(text) else [0.0, 1.0]
                for text in texts
            ]

    records = [
        _record("1", "Mì Ý Jolly", "Mì Ý sốt bò bằm"),
        _record("2", "Kem vani", "Kem vani cúp"),
    ]
    client = FakeClient()
    index_path = tmp_path / "search_index.npz"
    build_search_index(index_path, records, client)
    loaded = load_search_index(index_path, records, client.embed_model)
    assert loaded is not None

    client.calls.clear()
    results, mode = Retriever(records, loaded).hybrid_search(
        "Mì Ý có giá bao nhiêu?", client, top_k=1
    )
    assert client.calls == [["Mì Ý có giá bao nhiêu?"]]
    assert results[0].record.id == "1"
    assert mode == "Tìm kiếm index kết hợp"


def test_order_action_and_answer_url_filter() -> None:
    service = ChatService(
        Retriever([]), OllamaClient("http://127.0.0.1:1", "chat", "embed")
    )
    answer = service.respond("Đặt giúp chị một phần nhé", [])
    assert answer.action == "order"
    assert is_order_intent("Cho tôi thanh toán đơn này")
    assert not is_order_intent("Món này giá bao nhiêu?")
    assert not is_order_intent("Tôi không muốn đặt món")
    assert service.respond("Tôi không muốn đặt món", []).route == "social"
    assert sanitize_answer("Xem [thực đơn](https://example.test/menu) nhé") == (
        "Xem thực đơn nhé"
    )
    streamed = "".join(
        safe_stream_chunks(["Dạ, xem https://example.", "test/menu. Cảm ơn ạ."])
    )
    assert "http" not in streamed
    assert "Dạ, xem" in streamed
    assert "Cảm ơn" in streamed


def test_social_and_out_of_scope_routes_do_not_call_model() -> None:
    service = ChatService(
        Retriever([]), OllamaClient("http://127.0.0.1:1", "chat", "embed")
    )

    greeting = service.respond("Hello em nhé", [])
    outside = service.respond("Giải giúp tôi bài toán đạo hàm", [])

    assert greeting.route == "social"
    assert greeting.timings_ms["total"] < 200
    assert outside.route == "out_of_scope"
    assert not greeting.used_model and not outside.used_model


def test_follow_up_question_uses_previous_record() -> None:
    combo = _record("combo-1", "Combo Gà Giòn A", "Combo gà, mì và nước")
    combo.label = "combo"
    combo.price_vnd = 99000
    combo.components = [{"quantity": 1, "name": "Gà giòn", "size": ""}]
    service = ChatService(
        Retriever([combo]), OllamaClient("http://127.0.0.1:1", "chat", "embed")
    )

    answer = service.respond(
        "Phần đó giá bao nhiêu?",
        [
            {
                "role": "assistant",
                "content": "Dạ, đây là Combo Gà Giòn A ạ.",
                "source_ids": ["combo-1"],
            }
        ],
    )

    assert answer.route == "direct_lookup"
    assert "99,000" in answer.text
    assert answer.sources[0].id == "combo-1"


def test_runtime_data_has_valid_labels_and_component_links() -> None:
    records = load_records(Path("data/knowledge_base.jsonl"))
    by_id = {record.id: record for record in records}
    menu = [record for record in records if record.type == "menu"]
    stores = [record for record in records if record.type == "store"]

    assert menu
    assert all(record.label in {"dish", "combo"} for record in menu)
    assert stores and all(record.label == "address" for record in stores)
    assert any(record.label == "combo" and record.components for record in menu)

    linked_ids = {
        str(component["dish_id"])
        for record in menu
        for component in record.components
        if component.get("dish_id")
    }
    assert all(
        dish_id in by_id and by_id[dish_id].label == "dish" for dish_id in linked_ids
    )


def test_app_starts_without_ollama(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_AUTOSTART", "false")
    monkeypatch.setenv("SEARCH_INDEX_AUTOBUILD", "false")
    app = AppTest.from_file("../step_03_streamlit_app.py", default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "Jollibee tư vấn"
    assert app.chat_input
    assert all(
        button.value != "Đặt món trên kênh chính thức" for button in app.link_button
    )

    app.chat_input[0].set_value("Đặt giúp chị một phần nhé").run()
    assert not app.exception
    assert any(
        button.value == "Đặt món trên kênh chính thức" for button in app.link_button
    )
