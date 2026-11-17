# Chatbot tư vấn Jollibee

Đồ án chatbot tiếng Việt dùng RAG, Ollama và Streamlit. Chatbot tư vấn menu, giá,
cửa hàng, khuyến mãi và dịch vụ; không đặt hàng hoặc thanh toán.

## 1. Cấu trúc dự án

- `data/data.xlsx`: nguồn menu ban đầu, chỉ dùng làm fallback khi web không tải được.
- `data/knowledge_base.jsonl`: **file dữ liệu duy nhất mà chatbot sử dụng**. Mỗi dòng
  chứa một bản ghi menu, cửa hàng, FAQ, dịch vụ hoặc khuyến mãi cùng URL nguồn.
- `src/step_01_ingest.py`: crawl nguồn chính thức và tạo lại file JSONL theo cách atomic.
- `src/step_02_chatbot.py`: cấu hình, xử lý dữ liệu, kết nối Ollama, tìm kiếm và hội thoại.
- `step_03_streamlit_app.py`: giao diện web Streamlit.
- `tests/test_step_01_ingest.py`: kiểm thử thu thập và chuẩn hóa dữ liệu.
- `tests/test_step_02_chatbot.py`: kiểm thử các chức năng chatbot và giao diện.
- BM25 tìm ứng viên; `qwen3-embedding:0.6b` xếp hạng lại khi Ollama sẵn sàng.
- `qwen3:1.7b` tạo câu trả lời dựa trên ngữ cảnh đã truy xuất.

## 2. Cài đặt trên Windows

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Cài [Ollama](https://ollama.com/) và tải model:

```powershell
ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
```

## 3. Tạo dữ liệu

Crawl menu, cửa hàng, Help Center, khuyến mãi và dịch vụ chính thức:

```powershell
python -m src.step_01_ingest
```

Nếu đang ngoại tuyến, chỉ chuẩn hóa menu từ Excel:

```powershell
python -m src.step_01_ingest --offline
```

Lệnh luôn tạo đúng một đầu ra: `data/knowledge_base.jsonl`. Khi crawl menu chính
thức thành công, menu Excel cũ không được trộn vào để tránh xung đột giá.

## 4. Chạy ứng dụng

```powershell
streamlit run step_03_streamlit_app.py
```

Mặc định ứng dụng mở tại `http://localhost:8501`.

## 5. Kiểm tra chất lượng mã nguồn

```powershell
pytest -q
ruff check .
ruff format --check .
ty check
```

## 6. Giới hạn

- Đây là đồ án/demo, không phải kênh chính thức của Jollibee.
- Dữ liệu thay đổi theo thời gian; hãy chạy lại `python -m src.step_01_ingest` trước khi demo.
- Không suy đoán dị ứng, dinh dưỡng, tình trạng còn món hoặc phạm vi giao hàng nếu
  nguồn chính thức không cung cấp.
