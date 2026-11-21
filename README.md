# Chatbot tư vấn Jollibee

Đồ án chatbot tiếng Việt dùng RAG, Ollama và Streamlit. Chatbot tư vấn menu, giá,
cửa hàng, khuyến mãi và dịch vụ; không đặt hàng hoặc thanh toán.

Pipeline hiện hành và nhật ký thay đổi theo từng lần được ghi tại [`REPORT.md`](REPORT.md).

## 1. Cấu trúc dự án

- `data/knowledge_base.jsonl`: **file dữ liệu duy nhất mà chatbot sử dụng**. Mỗi dòng
  chứa một bản ghi menu, cửa hàng, FAQ, dịch vụ hoặc khuyến mãi cùng URL nguồn.
- Dữ liệu có trường `label`: `dish` cho món ăn, `combo` cho combo và `address` cho
  địa chỉ cửa hàng. Combo có `components` gồm số lượng, tên, size và `dish_id` khi
  liên kết được với một món bán độc lập.
- `src/step_01_ingest.py`: crawl nguồn chính thức và tạo lại file JSONL theo cách atomic.
- `src/step_02_chatbot.py`: cấu hình, xử lý dữ liệu, kết nối Ollama, tìm kiếm và hội thoại.
- `step_03_streamlit_app.py`: giao diện web Streamlit.
- `tests/test_step_01_ingest.py`: kiểm thử thu thập và chuẩn hóa dữ liệu.
- `tests/test_step_02_chatbot.py`: kiểm thử các chức năng chatbot và giao diện.
- BM25 tìm ứng viên; `qwen3-embedding:0.6b` xếp hạng lại khi Ollama sẵn sàng.
- `qwen3:1.7b` tạo câu trả lời dựa trên ngữ cảnh đã truy xuất.
- `data/search_index.npz`: embedding index sinh tự động; mỗi truy vấn chỉ cần
  embedding câu hỏi, không tính lại embedding của toàn bộ tài liệu.
- Các câu xã giao được trả lời tức thời; câu hỏi giá/thành phần có tên rõ được
  tra cứu trực tiếp. Các câu còn lại mới đi qua RAG và được hiển thị dạng luồng.
- Chatbot nhớ bản ghi được nhắc ở lượt trước trong cùng phiên để hiểu các câu như
  “phần đó giá bao nhiêu?”.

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

Crawl menu từ Help Center và catalog đặt món, cùng cửa hàng, FAQ, khuyến mãi và
dịch vụ chính thức:

```powershell
python -m src.step_01_ingest
```

Tạo lại search index sau khi crawl hoặc đổi embedding model:

```powershell
python -m src.step_02_chatbot --build-index
```

Lệnh tạo đầu ra `data/knowledge_base.jsonl` hoàn toàn từ các nguồn web chính thức.
Giá Help Center được ưu tiên; khoảng giá, SKU, thành phần và URL sản phẩm từ catalog
được lưu bổ sung trong metadata. Nếu catalog tạm thời không truy cập được, dữ liệu
Help Center vẫn được giữ và lỗi catalog xuất hiện trong báo cáo crawl.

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

Dataset phong cách tư vấn: `data/persona_dialogues.jsonl` (hội thoại tổng hợp có
`messages`, `source_ids`, `source_urls`, `synthetic`). Tạo lại bằng
`python -m src.step_01_ingest --persona`. Các mẫu món ăn có ngữ cảnh kèm theo để
học trả lời từ thông tin cung cấp, không coi giá là kiến thức cố định. File này
phục vụ huấn luyện sau này; ứng dụng hiện dùng prompt, ví dụ hội thoại và mẫu trả
lời đồng nhất để áp dụng giọng mới ngay, chưa fine-tune trọng số model.
Kho tri thức runtime vẫn chỉ là `data/knowledge_base.jsonl`.

- Đây là đồ án/demo, không phải kênh chính thức của Jollibee.
- Dữ liệu thay đổi theo thời gian; hãy chạy lại `python -m src.step_01_ingest` trước khi demo.
- Không suy đoán dị ứng, dinh dưỡng, tình trạng còn món hoặc phạm vi giao hàng nếu
  nguồn chính thức không cung cấp.

## 7. Địa chỉ nguồn lấy dữ liệu

Danh sách dưới đây được đối chiếu với cấu hình trong `src/step_01_ingest.py`.
Đây là các điểm bắt đầu của crawler; URL bài viết và sản phẩm chi tiết được lấy
tiếp từ những nguồn này.

### 7.1. Help Center: menu, cửa hàng và FAQ

| Nội dung | Trang đọc | API crawler sử dụng |
|---|---|---|
| Menu và giá | [Menu](https://help.jollibee.com.vn/hc/vi/articles/17575951266831) | [JSON menu](https://help.jollibee.com.vn/api/v2/help_center/vi/articles/17575951266831.json) |
| Danh sách cửa hàng | [Cửa hàng](https://help.jollibee.com.vn/hc/vi/articles/14378093877775) | [JSON cửa hàng](https://help.jollibee.com.vn/api/v2/help_center/vi/articles/14378093877775.json) |
| Câu hỏi thường gặp | [Help Center](https://help.jollibee.com.vn/hc/vi) | [Danh sách bài viết](https://help.jollibee.com.vn/api/v2/help_center/vi/articles.json?per_page=100) |

### 7.2. Catalog menu đặt món

- [Món mới món ngon](https://jollibee.com.vn/mon-moi-mon-ngon.html)
- [Gà giòn vui vẻ](https://jollibee.com.vn/ga-gion-vui-ve.html)
- [Mì Ý Jolly](https://jollibee.com.vn/mi-y-sot-bo-bam.html)
- [Gà sốt cay](https://jollibee.com.vn/ga-sot-cay.html)
- [Burger/Cơm](https://jollibee.com.vn/burger-com.html)
- [Phần ăn phụ](https://jollibee.com.vn/phan-an-phu.html)
- [Món tráng miệng](https://jollibee.com.vn/mon-trang-mieng.html)
- [Thức uống](https://jollibee.com.vn/thuc-uong.html)

Crawler lấy tên, mô tả, giá và thành phần từ thẻ sản phẩm, sau đó đọc trang chi tiết
khi có URL. Sản phẩm không có trang riêng dùng URL danh mục kèm `#product-ID` làm
định danh nguồn; phần neo này do crawler tạo, không đảm bảo website hỗ trợ cuộn tới món.

### 7.3. Khuyến mãi và dịch vụ

- [Danh mục khuyến mãi](https://jollibee.com.vn/blog/category/khuyen-mai): tìm các bài viết chi tiết.
- [Tổng quan dịch vụ](https://jollibee.com.vn/dich-vu)
- [Tiệc sinh nhật](https://jollibee.com.vn/dich-vu/kid-party)
- [Đơn hàng lớn](https://jollibee.com.vn/dich-vu/big-order)

### 7.4. Truy vết từng bản ghi

- `source_url`: URL nguồn chính của bản ghi trong `data/knowledge_base.jsonl`.
- `metadata.source_urls`: các nguồn bổ sung khi có hợp nhất dữ liệu.
- `metadata.catalog_category_url`: trang danh mục của sản phẩm catalog, khi có.
- `metadata.crawled_at`: thời điểm crawl khi được lưu; `updated_at` có thể là ngày
  cập nhật bài nguồn hoặc thời điểm thu thập tùy nguồn, không phải ngày hết hạn ưu đãi.
- `questions`: câu hỏi do code tạo, không phải nội dung trích nguyên văn từ website.

Website nguồn chính thức không đảm bảo mỗi bài khuyến mãi còn hiệu lực. Cần đối chiếu
thời hạn và điều kiện trong bài gốc trước khi tư vấn ưu đãi đang áp dụng.

### chạy model :
.\.venv\Scripts\python.exe -m streamlit run step_03_streamlit_app.py
