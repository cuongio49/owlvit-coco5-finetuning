# OWL-ViT Lab — Demo niên luận

## 1. Chạy ngay không cần cài đặt
Mở `index.html` bằng Chrome hoặc Edge. Đây là bản web độc lập, có toàn bộ dữ liệu minh họa nhúng sẵn; có thể chạy offline hoặc đưa lên GitHub Pages. Không cần GPU. Chọn 6 ảnh Test và 9 cấu hình để so sánh ảnh đã vẽ hộp gốc. Bộ lọc confidence (từ 0,15) chỉ tác động đến bảng dự đoán đã lưu; ảnh giữ nguyên ngưỡng 0,25. Màu xanh là GT, đỏ là dự đoán. Tab kết quả có số liệu toàn Test và xuất CSV. Tab suy luận thật cần backend.

## 2. Chạy suy luận thật trên Windows (Python 3.10)
1. Giải nén ZIP vào thư mục riêng.
2. Chạy `install.bat` (cài PyTorch CUDA 12.6 và Transformers 4.57.3 trong venv). Cần kết nối mạng và driver NVIDIA phù hợp. Nếu chỉ muốn chạy CPU, tạo venv rồi cài torch torchvision bằng `--index-url https://download.pytorch.org/whl/cpu`, tiếp theo `pip install -r requirements.txt`.
3. Chạy `start.bat`. Mở http://127.0.0.1:8000 nếu trình duyệt chưa tự mở thành công.
4. Tab Phát hiện ảnh mới: tải ảnh, chọn một trong chín cấu hình (có checkpoint hợp lệ), nhập tên lớp tiếng Anh phân cách dấu phẩy, chỉnh confidence và NMS rồi nhấn Chạy phát hiện. Lần đầu tải mô hình nền khoảng vài trăm MB từ Hugging Face. Server lưu model gần nhất trong RAM/VRAM; chuyển model sẽ nạp lại.

Hoặc dùng môi trường đã có torch/torchvision phù hợp: `python -m pip install -r requirements.txt`, `python app.py`. Không chạy server công khai; chỉ bind localhost, chưa có xác thực hoặc giới hạn tần suất phục vụ nhiều người dùng.

## 3. Trọng số và giao thức
- Nền `google/owlvit-base-patch32`, revision `cbc355fb364588351c5d51c7f74465e8e7ec6f72`. Không tự thay thế revision nếu tải thất bại. Nếu không thể tải revision, cần cấp cache Hugging Face chứa đúng revision hoặc kiểm tra lại kết nối/quyền truy cập.
- L2: adapter + hai detection heads từ `Resume_LoRA_B4.zip`, rank 8, alpha 16, dropout 0,05, Q/V bốn khối cuối Vision Encoder. SHA-256 `489cc0e133e4472723132ce9009705e8045ca232b8001cbb704a157f56005cd2`. `lora.py` trích từ notebook gốc; kiểm tra tensor và hash trước khi nạp. Trọng số nền không đóng gói.
- Backend hỗ trợ toàn bộ 8 cấu hình tinh chỉnh + Z0. H1/H2/NEG/R50 dùng thư mục `best_model` xuất bằng `save_pretrained`; L2/L3 dùng `adapter_heads.pt`, `base.json`, `config.json`, `processor/` như notebook LoRA gốc.
- Sao chép thư mục `best_model` gốc vào `checkpoints/<mã cấu hình>/best_model/` hoặc sao chép trực tiếp các tệp bên trong vào `checkpoints/<mã cấu hình>/`. Không đổi nội dung các tệp. NEG/R50 trong chương trình huấn luyện vẫn có tên H1/H2, cần chép đúng thư mục nhóm tương ứng.
- Nhấn Kiểm tra lại checkpoint trên giao diện. Trạng thái có tệp chưa phải chứng nhận nạp thành công: khi chạy, backend đối chiếu SHA-256 với `model_registry.json` trích từ bốn nhật ký test_lock.json. Nếu không khớp, từ chối nạp; không tự dùng Z0 thay thế. Khởi động lại server nếu thay checkpoint đang được cache.
- Best epoch: H1=13, H2=15, L2=8, L3=15, H1_NEG=2, H2_NEG=8, H1_R50=2, H2_R50=15. L2 có sẵn. Bảy mô hình còn lại cần bạn chép sau.
- Full checkpoint: giữ nguyên `model.safetensors`, `config.json`, `preprocessor_config.json`, các tệp tokenizer, vocab, merges. Adapter: giữ nguyên toàn bộ thư mục xuất từ notebook. Không dùng state.pt trung gian thay best_model đã khóa Test.
- Chế độ live áp dụng hậu xử lý như mã nguồn thực nghiệm: post-process OWL-ViT, cắt hộp theo ảnh, NMS theo lớp, tối đa 100 hộp. Cho phép chỉnh ngưỡng nên không phải phép đánh giá COCO mAP. Mặc định 5 prompt `a photo of a ...`. Thời gian forward loại trừ tải mô hình; không so trực tiếp với báo cáo.
- Ngoài năm lớp COCO5, kết quả L2 mang tính khảo sát, không có chứng minh về năng lực nhận biết lớp mới.

## 4. Nguồn minh chứng
- TN01: Prepare_COCO5_Dataset(1).zip (nhãn Test).
- TN02: Reports(3).zip (Z0/H1/H2).
- TN03: Resume_LoRA_B4 (2).zip (L2/L3).
- TN04: OWLViT_COCO5_NEG_Colab.zip / Reports.zip.
- TN05: Reports(4).zip.
- 54 ảnh đã được vẽ hộp từ các ZIP gốc, giữ nguyên byte; 6 ảnh Test × 9 cấu hình. Bảng dự đoán trích từ JSON gốc, số liệu tổng hợp lấy từ metrics.json.
- Ảnh COCO có nguồn và điều kiện cấp phép theo từng ảnh; kiểm tra quyền trước khi xuất bản công khai.

## 5. Kiểm thử
Giao diện offline và các chức năng lọc, chọn mô hình, tab thống kê được kiểm thử bằng trình duyệt. Backend được kiểm tra cú pháp và NMS; chưa chạy suy luận mô hình đầy đủ trong môi trường tạo sản phẩm do chưa có Transformers/trọng số nền. Không coi dữ liệu lưu sẵn là kết quả chạy mới.
