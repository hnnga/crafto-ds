# CRAFTO-DS · Thử đồ nhanh – chậm

Gradio cho phép so sánh **Chỉ S1**, **Luôn S2** và **Thích nghi** trên cùng cặp ảnh CatVTON và OOTDiffusion. Sau mỗi lần chạy, xem điểm pose, kết quả sau S1, ảnh cuối, lý do chuyển tầng, thời gian và số lần gọi VLM/LLM. Mỗi phiên có thư mục riêng trong `outputs/tryon_*/`, gồm ảnh đầu vào, ứng viên, mask, các bước sửa và `report.json`.

## Chạy cục bộ trên CPU

Dùng Linux x86_64, Bash, curl, sha256sum và [uv](https://docs.astral.sh/uv/). Chạy tại thư mục gốc của repo. Có thể dùng `crafto.ipynb` trên Colab.

```bash
bash scripts/setup.sh cpu
bash scripts/run.sh -m unittest discover -s tests -v
bash scripts/run.sh scripts/smoke.py
bash scripts/run.sh
```

- Script cài UI, MediaPipe và YOLOE vào ba môi trường riêng. Hai file trọng số YOLOE và MobileCLIP tải từ Ultralytics Assets v8.3.0 được kiểm tra SHA-256. Lần đầu sẽ chậm hơn do nạp mô hình.
- Smoke test dùng hai ảnh trong `person/` làm dữ liệu kiểm thử thay cho ứng viên. Nó che đồng hồ bằng mask trong bản sao tạm rồi kiểm tra việc phục hồi từng pixel. Đây chỉ là phép thử chức năng.
- Trên giao diện cổng 7860, chọn ảnh người và trang phục, mở **Dùng cặp ứng viên có sẵn** và tải hai ảnh đầu ra tương ứng của cùng người và trang phục. Chọn **Chỉ S1**. Không cần GPU hay khoá Gemini cho đường chạy này. Có thể dùng ảnh mẫu như smoke test để xem cơ chế chọn.
- Nếu để trống cả hai ô ứng viên, ứng dụng gọi hai bộ sinh trên GPU. Trong một phiên, bộ nhớ Gradio dùng lại cặp đã sinh khi ảnh vào và tham số sinh không đổi, kể cả seed -1. Đổi chế độ, ý định hay ngưỡng rồi chạy lại. Xoá bộ nhớ ứng viên để sinh lại. Khi so sánh thời gian, tách các lượt dùng lại ảnh (`tryon.reused`) khỏi lượt sinh thật.

## Môi trường và GPU

Mỗi worker chạy bằng `python -I`, nhận đường dẫn và tham số JSON. Mã nguồn của CatVTON và OOTDiffusion chỉ được thêm vào đường dẫn import của worker tương ứng. Không cài chung các file requirements. Dùng `CRAFTO_ENVS` để đổi thư mục mặc định `.venvs`. Nếu dùng môi trường đã có, đặt biến bên dưới thành đường dẫn tuyệt đối đến Python của từng môi trường. Biến đặt sẵn được ưu tiên.

| Thành phần | Python | Gói chính | Biến ghi đè |
|---|---|---|---|
| UI, Manager, Gemini | 3.12 | Gradio 5, google-genai | chạy bằng .venvs/ui/bin/python |
| Pose và Hands | 3.12 | MediaPipe 0.10.21, NumPy 1, OpenCV contrib | POSE_ENV_PYTHON |
| Phụ kiện | 3.12 | Ultralytics 8.3.228, Torch CPU, OpenCV | YOLO_ENV_PYTHON |
| CatVTON | 3.11 | Torch 2.4, Diffusers 0.25, Hub 0.25 | CATVTON_ENV_PYTHON |
| OOTDiffusion | 3.11 | Torch 2.4, Diffusers 0.24, ONNX Runtime 1.22.1 | OOT_ENV_PYTHON |
| Qwen Image Edit | 3.11 | Torch 2.8, Diffusers 0.35.2, bitsandbytes | HAND_ENV_PYTHON |

Trên máy NVIDIA hỗ trợ BF16, chạy thêm các lệnh sau khi chuẩn bị mã nguồn và checkpoint. Không cần nạp GPU để chạy lại đánh giá offline.

```bash
bash scripts/setup.sh gpu
export CATVTON_REPO_ROOT=/content/CatVTON
export OOT_REPO_ROOT=/content/OOTDiffusion/run
export CRAFTO_LOW_VRAM=1
bash scripts/run.sh scripts/check_gpu.py
bash scripts/run.sh
```

- CatVTON cần bản mã nguồn tương thích có `model/pipeline.py`, `model/cloth_masker.py` và `utils.py`. URL GitHub Zheng-Chong/CatVTON trong notebook cũ trả về 404 khi kiểm tra. Dùng bản lưu tin cậy của nhóm. Worker tải `zhengchong/CatVTON` và mô hình nền `booksforcharlie/stable-diffusion-inpainting` qua Hugging Face.
- [OOTDiffusion](https://github.com/levihsu/OOTDiffusion/tree/13ef0faba266cdde9febc8ad39be2395bbb89d9c) dùng thư mục **run**, với trọng số `levihsu/OOTDiffusion` ở gốc dự án OOT và `openai/clip-vit-large-patch14` trong `checkpoints/clip-vit-large-patch14`. Notebook có ô tải. Dùng HD cho áo trên và DC cho các loại khác. ONNX Runtime 1.16.2 của cấu hình cũ lỗi nạp thư viện trên máy Linux thử nghiệm. Bản 1.22.1 chạy được bước import.
- `HAND_EDIT_MODEL` mặc định là `ovedrive/qwen-image-edit-4bit`. Đặt `CRAFTO_LOW_VRAM=1` để giải phóng worker GPU sau mỗi tác vụ, đổi lại phải nạp lại mô hình. Mặc định giữ tiến trình để dùng lại. `CRAFTO_WORKER_TIMEOUT` mặc định 900 giây, gồm cả tải trọng số. Dùng `CRAFTO_DEVICE` cho CatVTON/Qwen, `OOT_DEVICE_ID` cho OOT. YOLOE mặc định dùng CPU.
- `scripts/check_gpu.py` có thể nhận tên riêng như `oot edit`. Công cụ kiểm tra import và CUDA, chưa kiểm tra trọng số hay khả năng sinh ảnh. Kiểm tra dung lượng ổ đĩa, VRAM, quyền truy cập và giấy phép từng mô hình trước khi chạy.
- Đặt `GEMINI_API_KEY` qua trình quản lý secret, hoặc `GEMINI_KEY_FILE` trỏ đến file JSON ngoài repo có trường `api_key`. Tuỳ chỉnh `GEMINI_MODEL` và `LLM_MODEL` theo tài khoản. Chỉ đọc khoá khi gọi S2. Thiếu khoá, lỗi API hoặc kế hoạch không hợp lệ sẽ giữ ảnh trước và báo cần xem lại.
- **Quyền riêng tư**. S2 gửi ảnh người, trang phục, ảnh hiện tại và ý định tới Gemini. Các baseline VLM cũng gửi ảnh. Chỉ dùng ảnh có sự đồng ý phù hợp. Ảnh, mask, prompt và báo cáo lưu trên ổ đĩa cho tới khi được xoá. Mặc định chỉ lắng nghe cục bộ. Tránh mở `--share` cho dịch vụ có thể dùng khoá hoặc GPU của bạn.

## Quyết định và ngưỡng

Các giá trị khởi tạo nằm ở `agents/signals.py`. Cần hiệu chỉnh bằng validation độc lập trước khi báo cáo kết quả.

1. Trừ trung điểm hông, chia độ dài từ hông đến trung điểm vai, tính cosine trên giao các mốc có visibility ≥ 0,50. Thiếu mốc neo hoặc thân dài bằng 0 trả về null. Chọn điểm cao hơn, hoà ưu tiên CatVTON. Δ là chênh lệch tuyệt đối. Nếu thiếu một điểm, Δ là null và Manager đánh dấu nghi ngờ.
2. Ghép tay theo khoảng cách cổ tay. Với 21 mốc mỗi tay, chuẩn hoá ba đốt theo tổng chiều dài từng ngón. Lấy q lớn nhất giữa cờ lệch số tay, 1 trừ độ tin cậy thấp hơn và độ lệch tỉ lệ tương đối lớn nhất. Hai ảnh đều không thấy tay cho q=0. MediaPipe Hands phiên bản này chỉ cung cấp điểm phân loại trái/phải, được dùng làm tín hiệu gần đúng. Đây không phải xác suất tay bị lỗi.
3. YOLOE xét ring, watch, bracelet, necklace. Ghi số lượng, confidence và IoU của hợp mask từng lớp so với ảnh gốc sau resize. Chỉ tự dán khi mọi detection gốc của lớp đạt 0,60, đích không thấy ở ngưỡng 0,15 và có mask. Nếu chỉ mất một trong nhiều món, độ tin cậy ở vùng giữa hai ngưỡng, hoặc vùng quanh mask thay đổi nhiều, S2 xem xét. Phép thử che khuất dùng sai khác tuyệt đối trung bình trên từng kênh RGB ngoài mask trong hộp mở rộng, ngưỡng 35/255. Đây là heuristic, có thể bỏ sót che khuất hoặc sai lệch vị trí. Không tự dán trước khi xem xét ý định người dùng.
4. Chuyển S2 khi pose < 0,95, Δ < 0,005, thiếu điểm, q > 0,45, phụ kiện mơ hồ hoặc có yêu cầu chưa xác nhận. Sau sửa, kiểm lại ảnh mới bằng S1 và tính lại pose. Δ chỉ xét lúc chọn ứng viên vì cặp ban đầu không đổi. Không dán lại món VLM xác định bị che. Nếu S2 xác nhận ảnh hiện tại đã đạt và không sửa, vòng lặp dừng. Một lệnh sửa không chứng minh ý định đã được đáp ứng. Nên chọn K ≥ 2 để còn lượt xác nhận sau sửa.
5. K chặn số vòng S2, kể cả lượt gặp lỗi. Mỗi vòng có thể gồm VLM, Planner và sửa bằng Qwen hoặc mask. Bộ đếm API tính riêng số lần gọi SDK, kể cả thử lại. **Luôn S2** bắt buộc vào vòng đầu khi K > 0 rồi kiểm lại bằng S1. Đây là đối chứng cùng kiến trúc mới, không tái hiện nguyên trạng Manager LLM cũ. **Chỉ S1** và K=0 không gọi API. Nếu còn tín hiệu khi hết ngân sách, báo cáo có `needs_review=true`.

## Thí nghiệm dùng chung ứng viên

Chuẩn bị JSONL, mỗi dòng một mẫu. Tách riêng validation và test, paired và unpaired, từng bộ dữ liệu. Nhãn `needs_fix` tuỳ chọn áp dụng cho ảnh sau S1, do người hoặc giám khảo độc lập cung cấp.

```json
{"id":"001","person":"P.png","cloth":"G.png","catvton":"cat.png","oot":"oot.png","cloth_type":"upper","split":"validation","needs_fix":true}
```

```bash
# Có gọi API và có thể gọi Qwen. Lưu kết quả S1 và luôn S2, K=1.
bash scripts/run.sh evaluate.py collect samples.jsonl --output outputs/pairs.jsonl
# Chỉ đọc file, không gọi API hay GPU.
bash scripts/run.sh evaluate.py replay outputs/pairs.jsonl --pose .93 .95 --delta .005 .01 --hand .4 .5 --seed 42 --output outputs/grid.jsonl
```

Replay so sánh S1, luôn S2, thích nghi, ngẫu nhiên cùng số ảnh chuyển và Oracle nếu đủ nhãn. Ghi tỉ lệ chuyển, chi phí API, thời gian trung vị/p95 ước lượng và precision/recall khi có nhãn. Chạy một bộ ngưỡng để xuất danh sách ảnh đã chọn. Nếu thêm `quality_s1` và `quality_s2` cho từng dòng trong pairs.jsonl (điểm từng ảnh, cao hơn tốt hơn), công cụ đánh dấu Pareto theo điểm trung bình và số lần gọi API. Tuỳ chọn `--bootstrap 1000` tính khoảng 95% cho điểm trung bình. Không dùng phép trung bình này cho FID/KID. Chi phí đo trên ứng viên có sẵn không gồm sinh ảnh. Cần chạy thật khi đổi ngưỡng làm thay đổi ảnh S1, khi K > 1 hoặc khi đo độ trễ triển khai.

Các đối chứng bổ sung dùng cùng một `report.json`. Mỗi lệnh ghi vào thư mục riêng bên cạnh báo cáo. Dùng đường dẫn thực của lần chạy, không nhận báo cáo từ nguồn không tin cậy.

```bash
bash scripts/run.sh baselines.py best_of_two "$REPORT"
bash scripts/run.sh baselines.py gate "$REPORT"
bash scripts/run.sh baselines.py one_step "$REPORT"
bash scripts/run.sh baselines.py judge_s1 "$REPORT"
bash scripts/run.sh baselines.py judge_final "$REPORT"
```

Best-of-two dùng Gemini chọn một ảnh, gate hỏi Gemini có cần dùng bản S2 đã lưu không, one_step gọi Qwen trên ảnh được chọn bằng pose. Hai lệnh judge yêu cầu `JUDGE_MODEL` khác mô hình nội bộ. Kiểm tra nhãn độc lập trước khi dùng làm Oracle. Các hàm này cần được xác minh với mô hình thật. Chưa tích hợp HandRefiner, HandCraft, IDM-VTON hoặc bộ tính FID/KID/SSIM/LPIPS. Chưa có kết quả nghiên cứu trên VITON-HD hay Dress Code.
