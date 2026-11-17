# Hướng dẫn cài đặt Chatbot Jollibee

Tài liệu này hướng dẫn cài đặt và chạy project trên một máy Windows mới.

## 1. Yêu cầu hệ thống

- Windows 10 hoặc Windows 11.
- Python 3.11 hoặc Python 3.12.
- Git.
- Kết nối Internet để cài thư viện và tải model.
- Khoảng 3 GB dung lượng trống cho hai model Ollama.

Kiểm tra Python và Git:

```powershell
py --version
git --version
```

## 2. Tải mã nguồn

Clone repository và chuyển vào thư mục project:

```powershell
git clone <URL_REPOSITORY>
cd Chatbot_Jolibee
```

Thay `<URL_REPOSITORY>` bằng đường dẫn GitHub/GitLab thực tế.

Nếu nhận project bằng file ZIP, hãy giải nén rồi mở PowerShell tại thư mục chứa
`requirements.txt` và `step_03_streamlit_app.py`.

Không sao chép `.venv` từ máy cũ sang máy mới. Mỗi máy cần tạo môi trường Python riêng.

## 3. Tạo môi trường Python

Tạo virtual environment bằng Python 3.12:

```powershell
py -3.12 -m venv .venv
```

Nếu máy chỉ có Python 3.11:

```powershell
py -3.11 -m venv .venv
```

Cài các thư viện của project:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 4. Tạo file cấu hình

Sao chép file cấu hình mẫu:

```powershell
Copy-Item .env.example .env
```

Cấu hình mặc định:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
CHAT_MODEL=qwen3:1.7b
EMBED_MODEL=qwen3-embedding:0.6b
TOP_K=5
KNOWLEDGE_FILE=data/knowledge_base.jsonl
ORDER_URL=https://jollibee.com.vn/
```

Không commit file `.env` lên repository.

## 5. Cài Ollama

Cài bằng Winget:

```powershell
winget install --id Ollama.Ollama --exact --accept-package-agreements --accept-source-agreements
```

Hoặc tải installer tại:

<https://ollama.com/download/windows>

Sau khi cài, đóng PowerShell và mở lại rồi kiểm tra:

```powershell
ollama --version
```

Nếu PowerShell vẫn chưa nhận lệnh `ollama`, cập nhật `PATH` cho phiên hiện tại:

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\Ollama;$env:Path"
ollama --version
```

## 6. Tải model

Tải model chat và model embedding:

```powershell
ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
```

Kiểm tra danh sách model:

```powershell
ollama list
```

Kết quả cần có:

```text
qwen3:1.7b
qwen3-embedding:0.6b
```

Ollama thường tự chạy nền trên Windows. Nếu API chưa hoạt động, chạy:

```powershell
ollama serve
```

Giữ cửa sổ này mở và dùng một cửa sổ PowerShell khác để chạy chatbot.

## 7. Chuẩn bị dữ liệu

Nếu repository đã có `data/knowledge_base.jsonl`, có thể bỏ qua bước này.

Crawl lại dữ liệu chính thức:

```powershell
.\.venv\Scripts\python.exe -m src.step_01_ingest
```

Chỉ tạo dữ liệu từ file Excel khi không có mạng:

```powershell
.\.venv\Scripts\python.exe -m src.step_01_ingest --offline
```

Chatbot chỉ đọc file dữ liệu hợp nhất:

```text
data/knowledge_base.jsonl
```

## 8. Chạy ứng dụng

Chạy Streamlit bằng Python trong virtual environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run step_03_streamlit_app.py
```

Mở trình duyệt tại:

<http://localhost:8501>

Nhấn `Ctrl+C` trong PowerShell để dừng ứng dụng.

## 9. Kiểm tra project

Chạy test:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Kiểm tra format, lint và kiểu dữ liệu:

```powershell
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ty.exe check
```

## 10. Các lỗi thường gặp

### Không tìm thấy lệnh `ollama`

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\Ollama;$env:Path"
ollama --version
```

Nếu vẫn lỗi, đóng toàn bộ cửa sổ PowerShell rồi mở lại.

### Không tìm thấy lệnh `streamlit`

Không cần gọi `streamlit` trực tiếp. Dùng Python trong virtual environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run step_03_streamlit_app.py
```

### Chatbot báo Ollama chưa sẵn sàng

Kiểm tra API và model:

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/version
ollama list
```

Nếu API chưa phản hồi:

```powershell
ollama serve
```

### Chưa có dữ liệu

```powershell
.\.venv\Scripts\python.exe -m src.step_01_ingest
```

## 11. Quy trình chạy nhanh

Sau khi đã cài Git, Python và Ollama:

```powershell
git clone <URL_REPOSITORY>
cd Chatbot_Jolibee

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env

ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b

.\.venv\Scripts\python.exe -m streamlit run step_03_streamlit_app.py
```
