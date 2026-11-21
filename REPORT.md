# Báo cáo pipeline Chatbot Jollibee

File này mô tả pipeline đang chạy và ghi lại thay đổi theo thứ tự thời gian. Mỗi
đợt cập nhật thêm một mục `Lần N — YYYY-MM-DD`; số lần tăng liên tục và ngày dùng
múi giờ Asia/Saigon.

## 1. Pipeline hiện hành

1. `src/step_01_ingest.py` đọc các nguồn chính thức đã khai báo, chuẩn hóa văn bản,
   giá, label, alias và thành phần combo.
2. Dữ liệu được hợp nhất và ghi atomic vào `data/knowledge_base.jsonl`. Đây là kho
   tri thức duy nhất được chatbot đọc khi chạy.
3. `src/step_02_chatbot.py --build-index` tạo embedding cho toàn bộ bản ghi và lưu
   `data/search_index.npz`. Index chỉ hợp lệ khi hash dữ liệu và embedding model khớp.
4. Khi nhận câu hỏi, router chia thành: xã giao tức thời, ngoài phạm vi, tra cứu
   trực tiếp, trả lời theo label hoặc RAG.
5. Trong cùng phiên, ID nguồn của câu trả lời được lưu trong session state. Câu nối
   tiếp có đại từ như “món này”, “phần đó” được gắn với bản ghi gần nhất.
6. Tra cứu trực tiếp dùng tên/alias cho giá và thành phần rõ ràng. RAG dùng BM25 kết
   hợp cosine trên dense index, lọc label theo ý định và loại kết quả dưới ngưỡng.
7. Model `qwen3:1.7b` chỉ nhận lịch sử gần nhất và tối đa bốn bản ghi phù hợp. Ollama
   giữ model trong bộ nhớ theo cấu hình và phát câu trả lời dạng stream.
8. Luồng đầu ra được lọc URL trước khi hiển thị. Nút đặt món chỉ
   xuất hiện khi có ý định đặt hàng không bị phủ định.
9. Streamlit lưu lịch sử riêng theo từng tab, hiển thị thời gian tổng và thời gian
   tới phần phản hồi đầu của lượt gần nhất.

## 2. Vai trò dữ liệu

- `data/knowledge_base.jsonl`: dữ liệu runtime cho retrieval và câu trả lời.
- `data/search_index.npz`: index sinh từ knowledge base; có thể tạo lại, không phải
  nguồn dữ liệu gốc.
- `data/persona_dialogues.jsonl`: hội thoại tổng hợp dành cho thử nghiệm fine-tune
  sau này. File này hiện không được nạp khi chatbot chạy và chưa dùng để cập nhật
  trọng số model.

## 3. Nhật ký cập nhật

### Lần 1 — 2026-11-21

Mục tiêu: làm hội thoại tự nhiên hơn, phản hồi nhanh hơn và giới hạn nội dung trong
giao tiếp cùng các chủ đề liên quan Jollibee mà chưa cần fine-tune.

Thay đổi theo thứ tự:

1. Thêm router cho xã giao, cảm xúc ngắn, ngoài phạm vi, tra cứu trực tiếp và RAG.
2. Thêm nhận diện phủ định để câu “không muốn đặt món” không hiện nút đặt hàng.
3. Lưu `source_ids` theo lượt và dùng bản ghi gần nhất cho câu hỏi nối tiếp.
4. Cho phép lọc nhiều label, thêm ngưỡng tin cậy và cache tối đa 128 embedding câu hỏi.
5. Rút gọn system prompt, lịch sử còn bốn message và ngữ cảnh còn bốn kết quả.
6. Thêm Ollama streaming, `keep_alive`, giới hạn context và giới hạn token đầu ra.
7. Lọc URL theo câu trước khi phát ra giao diện để URL không lộ giữa luồng.
8. Ghi thời gian retrieval, phản hồi đầu, sinh câu trả lời và tổng thời gian.
9. Cập nhật cấu hình mẫu, tài liệu cài đặt và bộ test hồi quy.

Kết quả kiểm thử:

- `pytest`: 17 test đạt.
- Ruff format/lint và `ty check`: đạt.
- Streamlit Agent API: trạng thái `ready`, không có exception hoặc cảnh báo console;
  câu phủ định không có link đặt món, câu yêu cầu đặt món có một link, câu RAG không
  chứa URL.

Số đo trên máy hiện tại, model `qwen3:1.7b` và index 429 bản ghi:

- Xã giao trực tiếp, 500 lượt: p95 khoảng 0,022 ms ở tầng service.
- Chuẩn bị retrieval cho câu gợi ý món: khoảng 178 ms.
- Lượt RAG đầu sau thời gian chờ: khoảng 14,5 giây để hoàn tất.
- Khi model đã nằm trong bộ nhớ: nội dung đầu xuất hiện khoảng 557 ms và hoàn tất
  khoảng 3,06 giây. Số đo thay đổi theo CPU/GPU và tải hệ thống.

Giới hạn còn lại:

- Thời gian model phụ thuộc CPU/GPU và trạng thái model đã được nạp hay chưa.
- Khuyến mãi không được khẳng định còn hiệu lực nếu nguồn không có thời hạn rõ ràng.
- Fine-tune chỉ được xem xét sau khi bộ đánh giá cho thấy lỗi phong cách còn lặp lại.

