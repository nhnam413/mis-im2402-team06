# NHÓM 06 – CHATBOT TƯ VẤN KHÁCH HÀNG JOLLIBEE LÊ VĂN SỸ

**Học phần:** Hệ thống thông tin quản lý (MAIS03010) · **Lớp:** IM2402 · **Đề tài:** T13

**Trạng thái:** Demo v2 chạy cục bộ phục vụ đồ án học phần; **không phải** hệ thống chính thức của Jollibee, không tiếp nhận đặt hàng, thanh toán, xác nhận hoàn tiền hoặc xử lý khiếu nại tự động.

## 1. Giới thiệu

Demo v2 có hai giao diện sử dụng Streamlit:

- **Chatbot khách hàng – `http://localhost:8501`:** hỏi đáp menu, giá, combo, địa chỉ, khuyến mãi, dịch vụ, FAQ; truy xuất kho dữ liệu JSONL bằng phương pháp tìm kiếm và có thể dùng mô hình Qwen qua Ollama khi dịch vụ sẵn sàng.
- **Dashboard quản trị – `http://localhost:8502`:** xem thống kê câu hỏi, KPI, chủ đề khách quan tâm; đếm số sample theo từng `label` của kho tri thức; quản lý bản ghi MySQL, xuất CSV/JSONL.

**Phân biệt hai chỉ số:** “Số câu hỏi về combo” lấy từ lịch sử câu hỏi của người dùng, còn “Số sample label `combo`” là số bản ghi tri thức được gắn nhãn combo. Không được coi chúng là cùng một thống kê.

## 2. Yêu cầu môi trường

- Windows 10/11, Python tương thích với `requirements.txt`, Internet khi tải thư viện/model hoặc crawl lại nguồn.
- **MySQL Server 8.x** đang chạy, thường ở `127.0.0.1:3306`; MySQL Workbench là giao diện quản lý, **không thay thế** MySQL Server.
- **Ollama** để sử dụng đầy đủ chức năng Qwen và tạo lại embedding index. Tải từ <https://ollama.com/>.
- Trình duyệt web, VS Code hoặc Terminal/PowerShell.

> Chưa có bằng chứng xác nhận một bộ phiên bản Python/MySQL/Ollama cố định chạy thành công trên máy mới; khi bàn giao hãy ghi lại các phiên bản đã dùng và kiểm tra từng bước dưới đây.

## 3. Cấu trúc thư mục cần nộp

Đặt các file này trong **cùng thư mục gốc dự án** (ví dụ `demo/`):

```text
project/
├── README.md                     # File hướng dẫn này
├── requirements.txt              # Thư viện Python
├── .env.example                  # Cấu hình mẫu, KHÔNG chứa mật khẩu thật
├── init_mysql.py                 # Tạo schema/bảng và nạp dữ liệu lần đầu
├── dashboard.py                  # Dashboard quản trị (bản đã sửa KPI/label)
├── step_03_streamlit_app (2).py  # Giao diện chatbot của bản tích hợp MySQL
├── src/
│   ├── step_01_ingest.py         # Thu thập/chuẩn hóa dữ liệu
│   ├── step_02_chatbot.py        # Tra cứu và sinh trả lời
│   └── database_service.py       # Kết nối MySQL, import/export, log
├── data/
│   ├── knowledge_base.jsonl      # Dữ liệu chatbot
│   ├── promotions.jsonl          # Nguồn khuyến mãi (nếu bản code sử dụng)
│   └── search_index.npz          # Chỉ mục embedding, có thể tạo lại
├── tests/                        # Các bài test, nếu có
└── demo_backup.mp4               # Video dự phòng 2–3 phút, dưới 50 MB
```

**Quan trọng:** Đây là danh sách file **phải gom từ các bản code thực tế**. Gói chatbot cũ và gói Dashboard/MySQL từng được lưu riêng; chỉ chép mỗi `README.md` **không** đủ để chạy demo. Trước khi nộp, xác nhận tất cả các file kể trên thực sự nằm trong repository. Nếu repo của nhóm đã đổi tên file, chỉnh các lệnh trong README cho trùng tên thật.

## 4. Cài đặt từng bước trên Windows (PowerShell)

### Bước 1 – Mở Terminal tại thư mục chứa code

Ví dụ trong VS Code: **File → Open Folder** → chọn thư mục dự án, sau đó **Terminal → New Terminal**. Kiểm tra bằng:

```powershell
Get-ChildItem
```

Phải nhìn thấy `dashboard.py`, `init_mysql.py`, `requirements.txt` và file chatbot.

### Bước 2 – Tạo môi trường Python và cài thư viện

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể dùng trực tiếp ` .\.venv\Scripts\python.exe ` thay cho `python` trong các lệnh bên dưới, hoặc mở Command Prompt và chạy `.venv\Scripts\activate.bat`. Không cần thay đổi chính sách bảo mật toàn máy để chạy demo.

**Kiểm tra:**

```powershell
python --version
python -m pip show streamlit pymysql pandas altair python-dotenv
```

Nếu gói `requirements.txt` của nhóm chưa bao gồm các thư viện Dashboard, bổ sung và cài `streamlit pandas altair pymysql python-dotenv` rồi cập nhật lại `requirements.txt` **trước khi nộp**.

### Bước 3 – Bật MySQL Server

Bật dịch vụ MySQL trên Windows (máy nhóm dùng tên dịch vụ `MySQL80` nếu đã cài theo cấu hình đó):

```powershell
Get-Service MySQL80
Start-Service MySQL80
```

Nếu tên dịch vụ khác, kiểm tra trong **Services** và khởi động dịch vụ MySQL tương ứng. `Start-Service` có thể yêu cầu mở PowerShell bằng quyền quản trị.

### Bước 4 – Tạo file `.env`

```powershell
Copy-Item .env.example .env
```

Mở `.env` rồi cấu hình tương ứng với MySQL trên máy:

```dotenv
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=THAY_BANG_MAT_KHAU_CUA_BAN
MYSQL_DATABASE=jollibee_chatbot
MYSQL_LOGGING=true

OLLAMA_BASE_URL=http://127.0.0.1:11434
CHAT_MODEL=qwen3:1.7b
EMBED_MODEL=qwen3-embedding:0.6b
KNOWLEDGE_FILE=data/knowledge_base.jsonl
SEARCH_INDEX_FILE=data/search_index.npz
```

`MYSQL_PASSWORD` bên trên **chỉ là chuỗi ví dụ**, không phải mật khẩu thật. Không đưa `.env` chứa mật khẩu lên GitHub, vào video hoặc ảnh chụp. Chỉ đưa `.env.example` không có bí mật.

### Bước 5 – Khởi tạo và nạp dữ liệu MySQL

Chạy trong thư mục gốc:

```powershell
python init_mysql.py
```

Theo gói Dashboard/MySQL của nhóm, chương trình này tạo cơ sở dữ liệu `jollibee_chatbot` và các bảng **`knowledge_items`** (bản ghi nội dung) và **`chat_logs`** (lịch sử câu hỏi/phản hồi), rồi nạp dữ liệu JSONL ban đầu **khi bảng tri thức còn trống**. Chạy lại lệnh không có nghĩa là xóa hoặc nạp đè tất cả dữ liệu cũ.

Có thể dùng MySQL Workbench để xác nhận database, hai bảng và số bản ghi. **Không khẳng định số bản ghi cố định**, vì dữ liệu trên các máy hoặc sau mỗi lần thử nghiệm có thể khác nhau.

### Bước 6 – Cài Ollama và hai mô hình

Sau khi cài và mở Ollama, dùng Terminal khác để tải mô hình:

```powershell
ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
ollama list
```

Nếu lệnh `ollama` không được nhận diện, kiểm tra Ollama đã cài và đang chạy, sau đó mở lại Terminal. Không ghi là tính năng AI/embedding hoạt động nếu Ollama chưa chạy được.

### Bước 7 – Chỉ tạo lại dữ liệu hoặc search index khi cần

Bản chatbot dùng `data/knowledge_base.jsonl` để **tra cứu lúc chạy**, không truy vấn MySQL trực tiếp cho từng câu hỏi. Nếu repository đã có JSONL và index thích hợp thì **không bắt buộc crawl lại ngay**. Khi muốn cập nhật dữ liệu từ các nguồn công khai:

```powershell
python -m src.step_01_ingest
```

Sau khi đổi dữ liệu hoặc mô hình embedding, chạy:

```powershell
python -m src.step_02_chatbot --build-index
```

**Chú ý:** Lệnh tạo lại index phụ thuộc Ollama/mô hình embedding. Trong lần kiểm thử trước, nhóm chưa hoàn tất kiểm chứng này vì Ollama không khả dụng; không tuyên bố đồng bộ tri thức mới đã thành công chỉ vì đã xuất JSONL.

## 5. Cách chạy Demo v2

Mở **hai Terminal khác nhau**, đều đứng tại thư mục dự án và đã cài thư viện Python.

**Terminal 1 – Chatbot:**

```powershell
python -m streamlit run "step_03_streamlit_app (2).py" --server.port 8501
```

Mở: <http://localhost:8501>

**Terminal 2 – Dashboard:**

```powershell
python -m streamlit run dashboard.py --server.port 8502
```

Mở: <http://localhost:8502>

> Trong README bản cũ, tên UI là `step_03_streamlit_app.py`; bản tích hợp Dashboard/MySQL được cung cấp có tên **`step_03_streamlit_app (2).py`**. README này dùng tên của bản tích hợp. Nếu nhóm chủ động đổi tên thành `step_03_streamlit_app.py`, hãy đổi đồng thời tên file trong repo và lệnh chạy.

Dừng chương trình bằng `Ctrl+C` tại từng Terminal.

## 6. Cách kiểm tra chức năng / kịch bản video dự phòng

1. Mở chatbot, hỏi 2–3 câu **đã thử trước** về thực đơn, combo, dịch vụ; quan sát câu trả lời thực tế. Không sử dụng câu hỏi có dữ liệu cá nhân thật.
2. Mở Dashboard, quan sát các thẻ **KPI**, biểu đồ câu hỏi theo chủ đề, phân loại `combo` và các chủ đề khác.
3. Mở tab **Dữ liệu chatbot theo label**, xem số sample của từng nhãn và xuất CSV nếu tính năng hoạt động.
4. Xem chức năng quản lý dữ liệu MySQL (danh sách, tìm kiếm, thêm/sửa/xóa bản ghi thử nghiệm). Không sửa dữ liệu nguồn quan trọng chỉ để quay video.
5. Nếu minh họa đồng bộ MySQL → JSONL, ghi rõ **xuất dữ liệu thành công khác với chatbot đã đọc được nội dung mới**; phải cập nhật index và kiểm tra câu trả lời thì mới được xác nhận vòng đồng bộ hoàn tất.

**Video dự phòng:** quay màn hình chương trình đang chạy thực tế khoảng **2–3 phút**, kích thước **dưới 50 MB**, định dạng MP4, tên gợi ý `demo_backup.mp4`. Đặt trong thư mục `demo/` và kiểm tra tệp phát được trước khi nộp.

## 7. Luồng dữ liệu và ý nghĩa các thống kê

```text
Trang web thông tin công khai / JSONL đã thu thập
                 │
                 ├─→ JSONL ─→ BM25/embedding ─→ Chatbot (Streamlit :8501)
                 │
                 └─→ Import ban đầu ─→ MySQL (knowledge_items)
                                          │
                                          └─→ Dashboard :8502 ─→ CRUD, KPI, biểu đồ label
Chatbot ──(nếu bật ghi log và MySQL hoạt động)──→ MySQL (chat_logs) ─→ KPI câu hỏi
Dashboard ──(xuất dữ liệu tri thức)──→ JSONL ─→ cần cập nhật index và thử lại
```

- **`knowledge_items`**: bản ghi kiến thức; label thường gặp `dish`, `combo`, `address` và các label khác thực tế có trong dữ liệu. Số sample = số bản ghi được tính theo label trong bảng; không đồng nghĩa số món combo đang bán.
- **`chat_logs`**: dữ liệu hội thoại được ghi nhận khi chức năng log MySQL hoạt động. KPI “Có phản hồi” không có nghĩa chatbot trả lời **đúng**; KPI “Cần xem lại” chỉ là tín hiệu cần kiểm tra.
- **Xuất JSONL**: không bảo đảm chỉ mục `search_index.npz` đã được cập nhật. Nếu chatbot không hiểu FAQ vừa thêm, cần kiểm tra bước tạo lại index và việc nạp lại dữ liệu.
- Dashboard hiện là công cụ quản trị chạy local; chưa nên coi đây là hệ thống có xác thực/phân quyền sẵn sàng công khai lên Internet.

## 8. Kiểm tra nhanh và xử lý lỗi thường gặp

| Hiện tượng | Kiểm tra và cách xử lý |
|---|---|
| `No module named streamlit` | Chạy lại `python -m pip install -r requirements.txt` trong đúng Python/venv. |
| Không mở được `localhost:8501` hoặc `8502` | Kiểm tra Terminal còn chạy, đúng tên file, đúng cổng; mỗi app chạy trong một Terminal. |
| `Can't connect to MySQL server` | Bật MySQL Server, kiểm tra host/port và dịch vụ thực tế. |
| `Access denied for user` | Kiểm tra `MYSQL_USER`, `MYSQL_PASSWORD`, quyền database trong `.env`. |
| Lỗi `src.database_service` | Kiểm tra `src/database_service.py` có trong cùng bộ source và Terminal đứng tại thư mục gốc. |
| Không thấy bảng hoặc không có sample | Kiểm tra có chạy `python init_mysql.py`, JSONL có dữ liệu và `.env` chỉ đúng database. |
| Không có câu hỏi trong Dashboard | Kiểm tra chatbot dùng bản tích hợp ghi log, `MYSQL_LOGGING=true`, kết nối MySQL; hỏi thử vài câu rồi tải lại Dashboard. |
| `ollama` không nhận lệnh / không kết nối | Kiểm tra đã cài và mở Ollama, thử `ollama list`; khởi động lại Terminal. |
| FAQ mới chưa được chatbot trả lời đúng | Kiểm tra xuất JSONL, nạp lại kho tri thức và tạo lại embedding index. **Chưa tính Pass nếu chưa thử lại**. |
| `Address already in use` | Dừng Streamlit cũ (`Ctrl+C`) hoặc chọn cổng trống và cập nhật URL truy cập. |
| Lỗi ký tự/đường dẫn file `(2)` | Giữ dấu ngoặc kép trong lệnh chạy: `"step_03_streamlit_app (2).py"`. |

Nếu repository có các bộ test từ dự án gốc, có thể chạy:

```powershell
python -m pytest -q
```

Đây là lệnh **kiểm tra**, không phải cam kết test sẽ Pass; kết quả phải ghi đúng những gì máy trả về.

## 9. Nguồn dữ liệu (tham khảo từ README của chatbot gốc)

Các điểm bắt đầu crawl được tài liệu gốc liệt kê; nội dung/giá/ưu đãi cần được xác minh lại theo ngày truy cập.

- Menu và giá: <https://help.jollibee.com.vn/hc/vi/articles/17575951266831>
- Danh sách cửa hàng: <https://help.jollibee.com.vn/hc/vi/articles/14378093877775>
- Help Center: <https://help.jollibee.com.vn/hc/vi>
- Danh mục sản phẩm: <https://jollibee.com.vn/mon-moi-mon-ngon.html>, <https://jollibee.com.vn/ga-gion-vui-ve.html>, <https://jollibee.com.vn/mi-y-sot-bo-bam.html>, <https://jollibee.com.vn/ga-sot-cay.html>, <https://jollibee.com.vn/burger-com.html>, <https://jollibee.com.vn/phan-an-phu.html>, <https://jollibee.com.vn/mon-trang-mieng.html>, <https://jollibee.com.vn/thuc-uong.html>
- Khuyến mãi: <https://jollibee.com.vn/blog/category/khuyen-mai>
- Dịch vụ: <https://jollibee.com.vn/dich-vu>, <https://jollibee.com.vn/dich-vu/kid-party>, <https://jollibee.com.vn/dich-vu/big-order>

Trong JSONL, các trường truy vết thường gồm `source_url`, `metadata.source_urls`, `metadata.crawled_at` và `questions` (câu hỏi do chương trình tổng hợp). Không coi câu hỏi tổng hợp là trích dẫn nguyên văn từ nguồn.

## 10. Giới hạn và lưu ý khi bàn giao

- Chỉ chạy bản demo học thuật cục bộ. Không đưa mật khẩu, `.env` thật, thông tin khách hàng hoặc dữ liệu cá nhân vào repo hay video.
- Không khẳng định mọi giá, chương trình khuyến mãi đang còn hiệu lực nếu chưa kiểm chứng nguồn và thời gian áp dụng.
- Không được mô tả chatbot truy vấn MySQL cho từng câu hỏi: chatbot **tra cứu JSONL**, MySQL phục vụ quản trị, thống kê và ghi log theo phiên bản tích hợp.
- Chức năng cập nhật kho tri thức/chỉ mục chưa được nhóm xác nhận hoàn toàn trong test TC23; cần thử lại với Ollama trước khi kết luận đã đạt.
- Gói Dashboard/MySQL từng được cung cấp **không có sẵn file SQL riêng**; schema được khai báo trong `src/database_service.py` và tạo bởi `init_mysql.py`. Nếu đề bài yêu cầu `schema.sql`/`seed.sql` độc lập, nhóm phải bổ sung các tệp này từ schema **thực tế**, không sử dụng SQL tự suy đoán.
- Nộp đầy đủ source + hướng dẫn này + video dự phòng; kiểm tra khả năng tái lập trên máy khác trước khi chốt commit GitHub.
