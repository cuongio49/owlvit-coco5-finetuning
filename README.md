# OWL-ViT Lab · Phát hiện đối tượng theo từ vựng mở trên COCO5

OWL-ViT Lab cho phép người dùng tải ảnh lên, nhập tên vật thể bằng tiếng Anh và xem mô hình khoanh vùng từng vật thể kèm điểm tin cậy. Dự án khảo sát mức cải thiện khi tinh chỉnh **OWL-ViT Base Patch32** trên năm lớp vật dụng thường gặp và so sánh chín cấu hình trên cùng **1.132 ảnh kiểm tra**.

**Kết quả chính.** Khi chỉ cập nhật 1,03% tham số, H1 phát hiện đúng 1.656 trong 3.670 đối tượng, so với 336 của mô hình gốc Z0. Đổi lại, số dự đoán thừa tăng từ 94 lên 2.609. L3 đạt **mAP cao nhất (19,99%)**, còn H1_NEG đạt **F1 cao nhất (43,20%)** ở ngưỡng tin cậy 0,25.

![Kết quả Z0 với các khung dự đoán trên ảnh chai nhựa](docs/images/owlvit-detection.webp)

*OWL-ViT Lab hiển thị vị trí, tên lớp và điểm tin cậy của từng dự đoán. Trạng thái checkpoint trong ảnh thuộc máy chạy thử.*

[Chạy thử](#chạy-thử) · [Checkpoint](#checkpoint) · [Dữ liệu](#dữ-liệu-coco5) · [Thực nghiệm](#thiết-kế-thực-nghiệm) · [Kết quả](#kết-quả) · [API](#api) · [Xử lý lỗi](#xử-lý-lỗi)

## Chạy thử

**Xem kết quả đã lưu.** Mở `index.html` trong trình duyệt và chọn chế độ so sánh. Giao diện có sẵn sáu ảnh kiểm tra với dự đoán của chín cấu hình. Chẳng hạn, trên ảnh `520077`, H1_NEG phát hiện đúng 10 trong 14 đối tượng riêng lẻ, còn Z0 phát hiện đúng 6. Chế độ này sử dụng dữ liệu đã lưu và có thể chạy ngoại tuyến.

**Phát hiện trên ảnh mới.** Khởi động backend bằng một trong hai cách dưới đây. Có thể thử ngay với `Z0` mà không cần tải tập COCO5 hoặc huấn luyện mô hình. Lần chạy đầu cần kết nối đến Hugging Face nếu máy chưa có đúng phiên bản mô hình nền trong bộ nhớ đệm.

### Windows với GPU NVIDIA

Mở PowerShell tại thư mục chứa `app.py`. Cần Python 3.10, trình khởi chạy `py` và trình điều khiển NVIDIA tương thích với bản PyTorch CUDA 12.6 mà tập lệnh sử dụng.

```powershell
.\install.bat
.\start.bat
```

`install.bat` tạo môi trường `.venv` và cài các thư viện. Những lần sau chỉ cần chạy `.\start.bat`. Mở [127.0.0.1:8000](http://127.0.0.1:8000) khi máy chủ đã sẵn sàng.

<details>
<summary>Cài đặt thủ công với CPU</summary>

Trên Windows, chạy các lệnh sau trong PowerShell thay cho `install.bat`.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Trên Linux, dùng Python 3.10 và thay đường dẫn đến trình thông dịch trong môi trường ảo.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

</details>

### Thử với ảnh của bạn

1. Mở giao diện từ địa chỉ máy chủ, chọn chế độ phát hiện và chọn `Z0`.
2. Nhập `bottle, cup, book, cell phone, backpack` hoặc thay bằng các lớp cần tìm.
3. Chọn một ảnh JPG, PNG hoặc WebP. Giữ ngưỡng tin cậy `0.25` và ngưỡng NMS `0.50` cho lần thử đầu tiên.
4. Nhấn **Chạy phát hiện**. Đọc nhãn và điểm tin cậy trên mỗi khung. Nếu có checkpoint khác, giữ nguyên ảnh, truy vấn và các ngưỡng khi đổi cấu hình để so sánh.

<details>
<summary>Xem giao diện thiết lập và tải ảnh</summary>

![Giao diện chọn mô hình, nhập năm lớp COCO5 và tải ảnh](docs/images/owlvit-setup.webp)

</details>

> Một vật thể có thể nhận nhiều khung. Trong ví dụ ở mục 4.12 của báo cáo, hai khung có điểm 74,71% và 29,17% cùng chỉ vào chai ngoài cùng bên phải. Đếm số khung sẽ tính chai này hai lần.

## Cấu trúc mã nguồn

| Thành phần | Vai trò |
| --- | --- |
| `index.html` | Giao diện web, ảnh minh họa, số liệu đã lưu và mã gọi API |
| `app.py` | Máy chủ FastAPI, kiểm tra ảnh, nạp mô hình, suy luận và lọc dự đoán |
| `lora.py` | Gắn các lớp LoRA vào nhánh ảnh và nạp những tham số đã tinh chỉnh |
| `model_registry.json` | Loại checkpoint, epoch được chọn và mã SHA-256 của các tệp cần đối chiếu |
| `checkpoints/` | Trọng số và cấu hình theo từng mã mô hình |
| `requirements.txt` | Các phụ thuộc của ứng dụng, gồm Transformers 4.57.3, FastAPI, Uvicorn và Pillow |
| `install.bat`, `start.bat` | Cài đặt và khởi động ứng dụng trên Windows |

Các lệnh trên phục vụ suy luận và xem kết quả. Để huấn luyện lại, cần thêm dữ liệu COCO5 và mã huấn luyện tương ứng với từng thí nghiệm. `app.py` chỉ nạp mô hình để suy luận.

## Checkpoint

`Z0` dùng [google/owlvit-base-patch32](https://huggingface.co/google/owlvit-base-patch32) tại revision `cbc355fb364588351c5d51c7f74465e8e7ec6f72`. L2 và L3 cũng cần phiên bản nền này để ghép trọng số LoRA.

| Nhóm | Thư mục ví dụ | Tệp cần có |
| --- | --- | --- |
| Z0 | Bộ nhớ đệm Hugging Face | Mô hình nền và bộ tiền xử lý đúng revision |
| H1, H2 và các bản NEG, R50 | `checkpoints/H1/` | `model.safetensors`, `config.json`, `preprocessor_config.json` và các tệp tokenizer theo registry |
| L2, L3 | `checkpoints/L2/` | `adapter_heads.pt`, `base.json`, `config.json` và thư mục `processor/` |

Chép nội dung của checkpoint vào `checkpoints/<mã cấu hình>/` hoặc giữ nguyên thư mục con `best_model/`. Ví dụ, hai đường dẫn `checkpoints/H1/model.safetensors` và `checkpoints/H1/best_model/model.safetensors` đều hợp lệ. Với các biến thể dữ liệu, dùng đúng tên như `H1_NEG` hoặc `H2_R50`.

Danh sách chín cấu hình cho biết các mô hình mà ứng dụng hỗ trợ. Số cấu hình chạy được trên máy phụ thuộc vào các tệp trọng số hiện có. Nếu chưa có checkpoint tinh chỉnh, hãy chọn `Z0`.

Kiểm tra [trạng thái backend](http://127.0.0.1:8000/api/status) sau khi thêm tệp. Trường `available` cho biết backend tìm thấy các tệp cần thiết hoặc nhận diện được Z0. Khi nạp mô hình tinh chỉnh, backend mới đối chiếu SHA-256 theo registry và từ chối checkpoint sai. Hãy khởi động lại máy chủ nếu vừa thay trọng số của mô hình đang lưu trong bộ nhớ.

## Dữ liệu COCO5

COCO5 là tập con của **MS COCO 2017**. Mỗi ảnh có thể chứa nhiều vật thể thuộc cùng một lớp hoặc nhiều lớp khác nhau. Năm truy vấn dùng trong thí nghiệm lần lượt là `bottle` (chai), `cup` (cốc), `book` (sách), `cell phone` (điện thoại di động) và `backpack` (ba lô).

| Tập | Nguồn | Số ảnh | Mục đích |
| --- | --- | ---: | --- |
| Huấn luyện | `train2017` | 23.450 | Cập nhật tham số |
| Xác thực | `train2017` | 2.605 | Chọn checkpoint theo mAP |
| Kiểm tra | `val2017` | 1.132 | So sánh chín cấu hình trên 3.670 đối tượng riêng lẻ |

Hai biến thể chỉ thay đổi tập huấn luyện.

- **COCO5_NEG** bổ sung 2.606 ảnh không có chú thích thuộc năm lớp đích, nâng tổng số lên 26.056 ảnh. Mỗi epoch có 2.345 lượt ảnh âm trong 23.450 lượt lấy mẫu. Ảnh âm chỉ đóng góp vào mất mát phân loại.
- **R50** giữ lại 11.725 ảnh sau khi lọc ảnh trùng, ảnh có độ phân giải thấp và ảnh chỉ chứa hộp quá nhỏ, sau đó lấy mẫu phân tầng. Cách chọn ảnh này cần được phân biệt với việc lấy ngẫu nhiên một nửa tập huấn luyện.

## Thiết kế thực nghiệm

![Sơ đồ đánh giá Z0 và tám cấu hình tinh chỉnh trên ba phiên bản dữ liệu](docs/images/experiment.png)

*Hình 3.1 trong báo cáo niên luận. Các nhánh dùng chung tập xác thực và tập kiểm tra.*

Mô hình chia ảnh 768 × 768 pixel thành lưới 24 × 24 mảnh. Mỗi vị trí tạo một hộp ứng viên. Đầu phân loại so sánh đặc trưng ảnh với các truy vấn văn bản, còn đầu hồi quy dự đoán vị trí và kích thước hộp. Với năm truy vấn, mô hình tạo 576 hộp và 2.880 điểm phân loại trước hậu xử lý.

**Z0** giữ nguyên trọng số tiền huấn luyện. Tám cấu hình còn lại giữ cố định bộ mã hóa văn bản và bắt đầu từ cùng mô hình nền. Lấy mẫu thường duyệt các ảnh theo thứ tự xáo trộn. Lấy mẫu có trọng số ưu tiên ảnh chứa lớp ít gặp và cho phép chọn lặp lại một ảnh.

| Cấu hình | Dữ liệu | Phạm vi tinh chỉnh | Lấy mẫu ảnh dương | Số epoch | Epoch được chọn |
| --- | --- | --- | --- | ---: | ---: |
| H1 | COCO5 | Hai đầu phát hiện | Thường | 16 | 13 |
| H2 | COCO5 | Hai đầu phát hiện | Có trọng số | 16 | 15 |
| L2 | COCO5 | Hai đầu và LoRA | Thường | 16 | 8 |
| L3 | COCO5 | Hai đầu và LoRA | Có trọng số | 16 | 15 |
| H1_NEG | COCO5_NEG | Hai đầu phát hiện | Thường | 8 | 2 |
| H2_NEG | COCO5_NEG | Hai đầu phát hiện | Có trọng số | 8 | 8 |
| H1_R50 | R50 | Hai đầu phát hiện | Thường | 16 | 2 |
| H2_R50 | R50 | Hai đầu phát hiện | Có trọng số | 16 | 15 |

<details>
<summary>Tham số và quy trình huấn luyện</summary>

- **Phạm vi cập nhật.** Hai đầu phát hiện có 1.579.526 tham số được cập nhật, tương đương 1,03%. LoRA bổ sung 98.304 tham số, nâng tổng số lên 1.677.830, tương đương 1,09%.
- **LoRA.** Áp dụng cho các phép chiếu query và value trong bốn khối cuối của bộ mã hóa ảnh, với `rank=8`, `alpha=16` và `dropout=0.05`.
- **Hàm mất mát.** Trên ảnh dương, thuật toán Hungarian ghép hộp dự đoán với nhãn thật. Focal Loss, L1 và GIoU có trọng số lần lượt là 1, 5 và 2. Focal Loss dùng α = 0,25 và γ = 2.
- **Tối ưu hóa.** AdamW với tốc độ học cố định `5e-5`, weight decay `0.01`, giới hạn chuẩn gradient `1.0` và seed cơ sở `42`. Các lượt chạy không dùng tăng cường dữ liệu hay dừng sớm.
- **Tổ chức lô.** L2 và L3 dùng 4 ảnh mỗi lô với AMP FP16. Các cấu hình tinh chỉnh còn lại dùng FP32, mỗi lô một ảnh và tích lũy gradient tối đa bốn lô.
- **Chọn mô hình.** Sau mỗi epoch, đánh giá trên tập xác thực. Chọn checkpoint có mAP xác thực cao nhất của từng cấu hình để đánh giá trên tập kiểm tra.

</details>

## Kết quả

Các chỉ số dưới đây tính theo **%** trên 1.132 ảnh kiểm tra. Bảng trình bày kết quả của toàn bộ tập kiểm tra, còn sáu ảnh trong giao diện dùng để minh họa từng trường hợp.

| Cấu hình | mAP | AP50 | AP75 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Z0 | 11,82 | 19,84 | 12,49 | **78,14** | 9,16 | 16,39 |
| H1 | 19,67 | 36,45 | 19,04 | 38,83 | **45,12** | 41,74 |
| H2 | 19,66 | 36,81 | 18,88 | 41,71 | 43,11 | 42,40 |
| L2 | 19,71 | 36,92 | **19,26** | 44,43 | 41,01 | 42,65 |
| L3 | **19,99** | **37,16** | 19,25 | 43,91 | 41,66 | 42,76 |
| H1_NEG | 19,33 | 36,78 | 18,84 | 44,64 | 41,85 | **43,20** |
| H2_NEG | 19,45 | 36,76 | 19,05 | 41,63 | 43,76 | 42,67 |
| H1_R50 | 19,39 | 36,67 | 18,91 | 45,82 | 37,82 | 41,44 |
| H2_R50 | 19,52 | 36,91 | 18,96 | 39,55 | 43,60 | 41,47 |

- **Khả năng tìm đủ vật thể.** Z0 đạt Precision 78,14% nhưng bỏ sót 3.334 đối tượng. H1 đạt Recall cao nhất và phát hiện đúng thêm 1.320 đối tượng.
- **Ảnh âm.** So với H1, H1_NEG giảm 704 dự đoán thừa nhưng bỏ sót thêm 120 đối tượng. Với cách lấy mẫu có trọng số, H2_NEG lại tăng 41 dự đoán thừa so với H2.
- **Quy mô dữ liệu.** Khi giảm một nửa số ảnh, mAP của H1_R50 và H2_R50 thấp hơn cấu hình tương ứng trên tập đầy đủ lần lượt 0,28 và 0,14 điểm phần trăm.
- **Vật thể nhỏ.** L2 đạt AP cao nhất trên nhóm nhỏ với 9,21%. Cùng cấu hình này đạt 48,85% trên nhóm lớn.

### Cách đọc chỉ số

Trong báo cáo, bước hậu xử lý dùng sàn điểm 0,15, loại hộp chồng lấn theo từng lớp bằng NMS ở IoU 0,50 và giữ tối đa 100 hộp mỗi ảnh. **mAP** tổng hợp AP của năm lớp trên 10 ngưỡng IoU từ 0,50 đến 0,95, bước 0,05. **AP50** và **AP75** dùng riêng ngưỡng IoU 0,50 và 0,75.

**Precision, Recall và F1** dùng ngưỡng tin cậy 0,25 và ghép các hộp cùng lớp ở IoU từ 0,50. Vì F1 phụ thuộc vào ngưỡng vận hành, cấu hình dẫn đầu F1 có thể khác cấu hình dẫn đầu mAP. Thay ngưỡng trên một ảnh trong demo chỉ thay đổi kết quả hiển thị của lần suy luận đó.

## API

Máy chủ mặc định chạy tại `http://127.0.0.1:8000`. Các lệnh dưới đây dùng PowerShell. Mở cửa sổ thứ hai trong khi backend đang chạy và thay `.\test.jpg` bằng đường dẫn ảnh của bạn.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/status | ConvertTo-Json -Depth 5
```

```powershell
curl.exe -F "image=@.\test.jpg;type=image/jpeg" -F "model=Z0" -F "queries=bottle,cup,book,cell phone,backpack" -F "confidence=0.25" -F "nms=0.50" http://127.0.0.1:8000/api/detect
```

`GET /api/status` trả về thiết bị, revision và trạng thái từng cấu hình. `POST /api/detect` nhận dữ liệu dạng `multipart/form-data`.

| Trường | Quy ước |
| --- | --- |
| `image` | Bắt buộc. JPEG, PNG hoặc WebP, tối đa 15 MiB và 25 triệu pixel |
| `queries` | Bắt buộc. Từ 1 đến 12 truy vấn phân cách bằng dấu phẩy, mỗi truy vấn tối đa 100 ký tự |
| `model` | Mã cấu hình, mặc định `Z0` |
| `confidence` | Ngưỡng điểm từ `0.05` đến `0.95`, mặc định `0.25` |
| `nms` | Ngưỡng IoU của NMS từ `0.10` đến `0.90`, mặc định `0.50` |

Backend chuyển `book` thành `a photo of a book` và giữ nguyên truy vấn đã bắt đầu bằng `a photo of `. Mỗi phần tử trong `predictions` gồm `label`, `query_index`, `score` và `bbox`. Hộp có dạng `[x, y, width, height]` theo pixel của ảnh đầu vào, với `(x, y)` là góc trên bên trái.

`forward_ms` đo thời gian chạy mô hình. `total_ms` bao gồm cả bước chuẩn bị đầu vào và hậu xử lý sau khi nạp mô hình. Cả hai đều loại trừ thời gian tải trọng số lần đầu.

## Xử lý lỗi

| Hiện tượng | Cách kiểm tra |
| --- | --- |
| Mở được giao diện nhưng không chạy được ảnh mới | Chạy `app.py` và truy cập địa chỉ máy chủ thay vì mở tệp HTML trực tiếp. |
| API trả về `400` hoặc `413` | Kiểm tra loại ảnh, kích thước, tên mô hình, số truy vấn và các ngưỡng. |
| API trả về `409` | Xem trường `detail` để tìm tệp còn thiếu trong thư mục checkpoint. |
| API trả về `503` | Đọc `detail`, kiểm tra môi trường Python, kết nối tới mô hình nền và mã SHA-256 của checkpoint. |
| Cổng 8000 đang được sử dụng | Chạy `.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001` rồi mở [127.0.0.1:8001](http://127.0.0.1:8001). |

## Giới hạn và hướng phát triển

Mỗi cấu hình tinh chỉnh chỉ được huấn luyện một lần. Thiết bị, cỡ lô, độ chính xác số học và số bước cập nhật khác nhau giữa các nhóm. Chênh lệch mAP giữa L3 và H2 là 0,33 điểm phần trăm. Cần lặp lại với nhiều seed trong cùng điều kiện để xác định mức đóng góp riêng của LoRA.

Giao diện cho phép nhập lớp mới, nhưng các số liệu trên chỉ áp dụng cho năm lớp COCO5. Tập kiểm tra đã được truy cập trong quá trình nghiên cứu và chỉ gồm ảnh có đối tượng đích. Các bước tiếp theo là đánh giá trên tập độc lập có cả ảnh âm và lớp mới, đối chiếu R50 với mẫu ngẫu nhiên cùng kích thước và bổ sung Faster R-CNN cùng OWLv2 làm mô hình đối chứng.

## Thông tin đề tài

**Tìm hiểu và đánh giá thực nghiệm mô hình OWL-ViT cho tác vụ phát hiện đối tượng theo từ vựng mở**  
Niên luận ngành Khoa học máy tính, Đại học Cần Thơ, 2026  
Sinh viên thực hiện **Thạch Ngọc Cường** (B2308349) · Giảng viên hướng dẫn **TS. Nguyễn Tí Hon**

Quy trình và cấu hình được trình bày tại Hình 3.1, Bảng 3.6 và Bảng 3.8 của báo cáo. Số liệu kiểm tra lấy từ Bảng 4.3, Bảng 4.4 và Bảng 4.12. Mục 4.12 minh họa giao diện OWL-ViT Lab.

### Tài liệu tham khảo

- Minderer và cộng sự (2022). [Simple Open-Vocabulary Object Detection with Vision Transformers](https://doi.org/10.1007/978-3-031-20080-9_42).
- Lin và cộng sự (2014). [Microsoft COCO: Common Objects in Context](https://doi.org/10.1007/978-3-319-10602-1_48).
- Google. [OWL-ViT Base Patch32 trên Hugging Face](https://huggingface.co/google/owlvit-base-patch32).
