# Chatbot hỗ trợ khách hàng Jollibee – Demo v1

## Giới thiệu
Đây là bản demo học tập của chatbot hỗ trợ khách hàng. Chatbot tìm câu trả lời
từ dữ liệu CSV mẫu. Đây chưa phải hệ thống chính thức của Jollibee và chưa phải
mô hình AI đã được huấn luyện.

## Công nghệ
- Python
- Flask
- Pandas
- HTML, CSS, JavaScript
- CSV

## Cấu trúc
- `app.py`: máy chủ Flask và API `/chat`
- `knowledge.py`: tìm câu trả lời từ CSV
- `data/knowledge_base.csv`: dữ liệu mẫu
- `templates/index.html`: giao diện
- `static/style.css`: định dạng giao diện
- `static/script.js`: gửi câu hỏi đến Flask

## Cài đặt
Mở Terminal tại thư mục dự án và chạy:

```bash
python -m pip install -r requirements.txt
```

## Khởi chạy

```bash
python app.py
```

Mở trình duyệt tại:

`http://127.0.0.1:5000`

## Lưu ý dữ liệu
Các câu trả lời trong CSV là dữ liệu minh họa để thử nghiệm kỹ thuật.
Cần xác minh menu, giá, khuyến mãi, giờ hoạt động và chính sách với nguồn
Jollibee chính thức trước khi công bố hoặc sử dụng như thông tin thực tế.

## Giới hạn Demo v1
- So khớp từ khóa đơn giản, chưa phải RAG/vector search.
- Chưa tích hợp mô hình AI bên ngoài.
- Chưa fine-tune/huấn luyện mô hình.
- Cần kiểm thử thêm với bộ câu hỏi thực tế.
