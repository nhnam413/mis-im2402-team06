# AI LOG – NHÓM 06

**Đề tài:** Xây dựng chatbot hỗ trợ tư vấn khách hàng tại Jollibee Lê Văn Sỹ  
**Học phần:** Hệ thống thông tin quản lý  
**Lớp:** IM2402 – Nhóm 06

| Giai đoạn | Công cụ AI sử dụng | Nội dung nhờ AI hỗ trợ | Kết quả nhóm sử dụng | Những hạn chế và cách nhóm xử lý |
|---|---|---|---|---|
| **Phase 1 – Phân tích hiện trạng** | ChatGPT | Nhóm sử dụng AI để tham khảo cách xây dựng câu hỏi phỏng vấn, danh sách nội dung cần quan sát và cách trình bày quy trình tư vấn khách hàng hiện tại của Jollibee. | Nhóm xây dựng được 14 câu hỏi phỏng vấn, 10 nội dung quan sát và kế hoạch khảo sát. Đồng thời, nhóm mô tả quy trình khách hàng liên hệ cửa hàng, nhân viên tiếp nhận, kiểm tra thông tin và trả lời. | AI chỉ hỗ trợ xây dựng câu hỏi và mô tả quy trình, không thể thay thế việc khảo sát thực tế. Vì vậy, nhóm cần đối chiếu nội dung với thông tin thu thập được và không sử dụng câu trả lời do AI tự tạo làm kết quả phỏng vấn. |
| **Phase 2 – Phân tích yêu cầu** | ChatGPT | Nhóm nhờ AI hỗ trợ tổng hợp các vấn đề đã phân tích và gợi ý những chức năng cần có của chatbot. Sau đó, nhóm sắp xếp các yêu cầu thành hai nhóm chức năng và phi chức năng. | Nhóm xây dựng danh sách 7 yêu cầu chức năng (FR01–FR07) và 6 yêu cầu phi chức năng (NFR01–NFR06), gồm tư vấn khách hàng, thông tin khuyến mãi, dịch vụ, quản lý nội dung, tốc độ và bảo mật. | Một số yêu cầu do AI đề xuất có thể chưa phù hợp với nhu cầu thực tế hoặc phạm vi đồ án. Nhóm xem xét lại danh sách, phân loại các yêu cầu và cần đối chiếu với thông tin khảo sát trước khi sử dụng. |
| **Phase 3 – Thiết kế giải pháp** | ChatGPT | Nhóm sử dụng AI để tham khảo cách thiết kế chatbot, so sánh chatbot sử dụng từ khóa với chatbot có AI và tìm hiểu cách kết nối các thành phần trong hệ thống. | Nhóm lựa chọn hướng phát triển chatbot bằng Python, sử dụng Streamlit làm giao diện và MySQL để quản lý dữ liệu. Ngoài ra, nhóm tìm hiểu cách kết hợp tìm kiếm thông tin và AI để hỗ trợ trả lời khách hàng. | AI đề xuất nhiều công nghệ và chức năng khác nhau, nhưng không phải tất cả đều phù hợp. Nhóm lựa chọn những thành phần có thể triển khai và phân biệt rõ demo v1 sử dụng Flask, từ khóa với demo v2 được phát triển thêm. |
| **Phase 4 – Xây dựng Demo** | ChatGPT | Nhóm nhờ AI hỗ trợ giải thích mã nguồn Python, tìm lỗi trong quá trình lập trình và tham khảo cách kết nối chatbot, MySQL và Dashboard. | Nhóm xây dựng demo chatbot trên Streamlit tại `localhost:8501` và Dashboard quản lý dữ liệu tại `localhost:8502`. Hệ thống sử dụng MySQL để lưu dữ liệu và có chức năng xuất dữ liệu sang JSONL phục vụ chatbot. | Trong quá trình xây dựng, một số phần chạy chưa đúng như mong muốn. Đặc biệt, sau khi cập nhật FAQ mới, chatbot chưa trả lời đầy đủ nội dung. Nhóm kiểm tra quá trình đồng bộ dữ liệu và xác định còn thiếu bước cập nhật chỉ mục tìm kiếm; việc kiểm chứng cuối cùng chưa hoàn tất. |
| **Phase 5 – Kiểm thử hệ thống** | ChatGPT | Nhóm sử dụng AI để tham khảo các tình huống kiểm thử, cách ghi kết quả mong đợi, kết quả thực tế và cách phân loại lỗi của chatbot. | Nhóm thực hiện bộ 23 Test Case, trong đó có 13 Pass, 7 Fail, 2 chưa xác minh và 1 chưa hoàn tất. Qua kiểm thử, nhóm phát hiện một số lỗi về câu hỏi rỗng, thông tin thực đơn, chuyển yêu cầu sang nhân viên và hiển thị dữ liệu cá nhân. | Không phải trường hợp nào AI gợi ý cũng phù hợp với hệ thống. Nhóm căn cứ vào kết quả chạy thử để đánh giá, không tự đánh dấu Pass. Đối với TC23, do chưa hoàn thành kiểm tra cập nhật dữ liệu nên nhóm giữ trạng thái chưa hoàn tất. |
| **Phase 6 – Lập kế hoạch và phân tích tài chính** | ChatGPT | Nhóm nhờ AI hỗ trợ lập kế hoạch thực hiện dự án, tham khảo cách xây dựng biểu đồ Gantt và cách tính các chỉ số tài chính như ROI, NPV, IRR và thời gian hoàn vốn. | Nhóm xây dựng kế hoạch dự án và bảng tính dòng tiền dự kiến trong 5 năm. Với kịch bản cơ sở mang tính giả định, vốn đầu tư ban đầu là 12 triệu đồng, ROI khoảng 37,59%, NPV khoảng 8,21 triệu đồng, IRR khoảng 35,60% và thời gian hoàn vốn khoảng 2,32 năm. | Các số liệu AI hỗ trợ tính toán chỉ mang tính tham khảo, không phải số liệu kinh doanh thực tế của Jollibee. Nhóm cần đối chiếu công thức trong Excel, kiểm tra các giả định về chi phí và lợi ích trước khi đưa ra nhận xét. |
| **Phase 7 – Chuyển đổi và vận hành** | ChatGPT | Nhóm sử dụng AI để tham khảo cách viết hướng dẫn sử dụng chatbot, lập kế hoạch đào tạo nhân viên và đề xuất phương án chuyển đổi khi đưa hệ thống vào sử dụng. | Nhóm đề xuất phương án vận hành song song: chatbot hỗ trợ giải đáp những câu hỏi thường gặp, còn nhân viên tiếp tục xử lý các tình huống phức tạp. Ngoài ra, nhóm xây dựng nội dung hướng dẫn sử dụng và kế hoạch vận hành cơ bản. | Những phương án AI đưa ra chủ yếu dựa trên tình huống giả định, chưa thể áp dụng ngay tại cửa hàng. Nhóm cần xem xét điều kiện thực tế, kiểm tra tài liệu hướng dẫn với người dùng và điều chỉnh trước khi triển khai chính thức. |

## Kết luận

Trong quá trình thực hiện đồ án, nhóm sử dụng ChatGPT như một công cụ hỗ trợ tìm hiểu kiến thức, xây dựng tài liệu, lập trình và kiểm tra kết quả. AI giúp nhóm tiết kiệm thời gian và có thêm hướng giải quyết khi gặp khó khăn.

Tuy nhiên, các nội dung do AI tạo ra không phải lúc nào cũng chính xác hoặc phù hợp với hệ thống. Vì vậy, nhóm cần kiểm tra lại bằng tài liệu, mã nguồn và kết quả chạy thử thực tế. Nhóm chịu trách nhiệm đối với những nội dung được sử dụng trong đồ án.

---

## Nhật ký cập nhật ngày 02/12/2026 – Điều chỉnh xác minh khuyến mãi

**Công cụ AI sử dụng:** ChatGPT.

**Vấn đề phát hiện:** Khi khách hỏi “Jollibee có giảm 50% không?”, chatbot từng phản hồi bằng danh sách món có giá 50.000 đồng. Câu trả lời này không xác nhận đúng thông tin khuyến mãi và dễ gây nhầm lẫn giữa tỷ lệ giảm (%) với giá bán (đồng).

**Nội dung nhóm nhờ AI hỗ trợ và thay đổi trong bản mã đề xuất:**

1. Xem xét file giao diện `demo/step_03_streamlit_app (2).py` và xác định luồng xử lý câu hỏi gọi `service.prepare(prompt, prior_history)` rồi mới gọi `service.stream_prepared(prepared)` khi cần sinh câu trả lời.
2. Đề xuất và tạo các bản chỉnh sửa `step_03_streamlit_app_change_request.py` và `step_03_streamlit_app_FIXED.py`, bổ sung hàm nhận diện câu hỏi xác nhận mức giảm theo phần trăm (ví dụ “giảm 50%”, “sale 30%”).
3. Bổ sung bước kiểm tra khuyến mãi dựa trên dữ liệu `promotions.jsonl`: chỉ xác nhận ưu đãi khi có căn cứ đã kiểm chứng và thông tin hiệu lực phù hợp; nếu chưa đủ căn cứ thì thông báo chưa xác minh và hướng người dùng đến nguồn chính thức, không tự suy diễn.
4. Đặt nhánh kiểm tra trước bước gọi RAG/Ollama tại giao diện Streamlit, đồng thời giữ luồng xử lý cũ đối với câu hỏi chung như “Jollibee có khuyến mãi gì?”. Bản `FIXED` bổ sung dấu hiệu nhận biết tính năng đã được nạp trong sidebar để hỗ trợ kiểm tra đúng file đang chạy.
5. Hướng dẫn câu lệnh chạy từ thư mục gốc: `python -m streamlit run ".\demo\step_03_streamlit_app_change_request.py" --server.port 8501`.

**Kết quả và tình trạng kiểm thử:** Đã có bản mã đề xuất để thay vào ứng dụng; tuy nhiên phản hồi thực tế do nhóm cung cấp vẫn xuất hiện danh sách món 50.000 đồng khi hỏi giảm 50%. Vì vậy, **chưa thể xác nhận yêu cầu thay đổi đã Pass** trên môi trường chạy thực tế. Cần kiểm tra đúng file đang chạy, thử lại câu hỏi giảm 50%/30% và câu hỏi khuyến mãi chung, đồng thời đối chiếu với dữ liệu nguồn.

**Hạn chế và hướng xử lý tiếp:** Các thay đổi nêu trên thuộc lớp giao diện `step_03`; **chưa sửa trực tiếp** tầng logic `demo/src/step_02_chatbot.py`. Để quy tắc áp dụng nhất quán cho mọi nơi gọi `ChatService`, nhóm cần triển khai xác minh ưu đãi trong `ChatService.prepare()`, sau đó kiểm thử hồi quy và ghi nhận kết quả thực tế.
