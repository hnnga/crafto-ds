# CRAFTO-DS · Thử đồ nhanh – chậm

Gradio cho phép so sánh **Chỉ S1**, **Luôn S2** và **Thích nghi** trên cùng cặp ảnh **DeCo-VTON và OOTDiffusion**. Có thể đổi ứng viên thứ nhất sang CatVTON để đối chứng. Sau mỗi lần chạy, xem điểm pose, kết quả sau S1, ảnh cuối, lý do chuyển tầng, thời gian và số lần gọi VLM/LLM. Mỗi phiên có thư mục riêng trong `outputs/tryon_*/`, gồm ảnh đầu vào, ứng viên, mask, các bước sửa và `report.json`.

## Chạy cục bộ trên CPU

Dùng Linux x86_64, Git, Bash, curl, sha256sum và [uv](https://docs.astral.sh/uv/). Chạy tại thư mục gốc của repo. Có thể dùng `crafto.ipynb` trên Colab.

```bash
bash scripts/setup.sh cpu
bash scripts/run.sh -m unittest discover -s tests -v
bash scripts/run.sh scripts/smoke.py
bash scripts/run.sh
```

- Script cài UI, MediaPipe và YOLOE vào ba môi trường riêng. Script tải `yoloe-26l-seg.pt` và `mobileclip2_b.ts` từ [Ultralytics Assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) vào `.venvs/models` và kiểm tra SHA-256 của cả hai file. Lần đầu sẽ chậm hơn do nạp mô hình.
- Nếu đã cài bản cũ, chạy `bash scripts/setup.sh yolo` rồi khởi động lại ứng dụng. Lệnh này chỉ cập nhật môi trường YOLOE và hai file trọng số. Để dùng bản mặc định, bỏ giá trị `ACCESSORY_MODEL_PATH` nếu đang trỏ tới checkpoint cũ. Nếu dùng `YOLO_ENV_PYTHON` riêng, cập nhật môi trường đó theo `requirements/yolo.txt`. Có thể đổi thư mục trọng số bằng `CRAFTO_MODEL_DIR` khi cài và khi chạy.
- Smoke test dùng hai ảnh trong `person/` làm dữ liệu kiểm thử thay cho ứng viên. Nó che đồng hồ bằng mask trong bản sao tạm rồi kiểm tra việc phục hồi từng pixel. Đây chỉ là phép thử chức năng.
- Trên giao diện cổng 7860, chọn ảnh người, trang phục và tên bộ sinh ứng viên thứ nhất, mở **Dùng cặp ứng viên có sẵn** và tải hai ảnh đầu ra tương ứng của cùng người và trang phục. Chọn **Chỉ S1**. Không cần GPU hay khoá Gemini cho đường chạy này. Có thể dùng ảnh mẫu như smoke test để xem cơ chế chọn.
- Nếu để trống cả hai ô ứng viên, ứng dụng gọi hai bộ sinh trên GPU. Trong một phiên, bộ nhớ Gradio dùng lại cặp đã sinh khi ảnh vào và tham số sinh không đổi, kể cả seed -1. Đổi chế độ, ý định hay ngưỡng rồi chạy lại. Thay bộ sinh, checkpoint, độ phân giải hoặc nội dung mask sẽ làm mất hiệu lực của cặp đã lưu. Xoá bộ nhớ ứng viên để sinh lại. Khi so sánh thời gian, tách các lượt dùng lại ảnh (`tryon.reused`) khỏi lượt sinh thật.

## DeCo-VTON

Bản tích hợp cài [mã nguồn chính thức](https://github.com/Levinna/DeCo-VTON/tree/d57a40e616562e90733a1b7d45d3df8b5f92e24c) tại một commit cố định vào `.venvs/deco`. Không cần CatVTON, SCHP hay Detectron2 cho cặp mặc định. Tác giả cấp phép [CC BY-NC-SA 4.0 cho mã và CC BY-NC 4.0 cho trọng số](https://github.com/Levinna/DeCo-VTON#-license). Kiểm tra điều kiện phi thương mại trước khi sử dụng.

Trong mục **Sinh ảnh**, mặc định `auto` chọn checkpoint theo loại trang phục. Với áo thuộc DressCode, chọn `dresscode` và OOT mode `dc` để dùng đúng bộ dữ liệu.

| Loại | DeCo-VTON khi chọn auto | OOT khi chọn auto |
|---|---|---|
| `upper` | VITON-HD | hd |
| `lower`, `overall` | DressCode | dc |

- DeCo-VTON mặc định dùng ảnh 768×1024, DDIM, 50 bước, CFG 2.5 và ghép lại nền gốc theo mask làm mờ biên. Đổi chiều cao sang 512 để thử 384×512. OOT vẫn xuất 768×1024. Nên dùng 1024 để so sánh ở cùng kích thước.
- Nếu để trống mask, OOT chạy trước và lưu mask nhị phân từ bước phân vùng người. DeCo-VTON nhận ảnh người gốc, trang phục và mask đó. Ảnh sinh bởi OOT không được dùng làm đầu vào cho DeCo-VTON. Hai bộ sinh có thể cùng bị ảnh hưởng nếu phân vùng sai.
- Có thể cung cấp PNG xám khớp với ảnh người. Trắng là vùng cần thử đồ, đen là vùng giữ lại. Hỗ trợ cả 0/1 và 0/255. Mask tải lên chỉ áp dụng cho DeCo-VTON. Nên dùng agnostic mask chuẩn của bộ dữ liệu khi đối chiếu bài báo. Kiểm tra `deco_mask.png` và `tryon.decovton_meta` trong phiên sinh mới để biết nguồn mask, checkpoint và seed thực tế.
- Worker tự lấy UNet từ [levinna/DeCo-VTON](https://huggingface.co/levinna/DeCo-VTON), VAE từ [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) và scheduler từ [stable-diffusion-v1-5/stable-diffusion-inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting). Lần chạy đầu cần mạng hoặc checkpoint cục bộ.

### Chạy riêng khi đã có mask

Sau bước `setup.sh cpu` trên máy GPU, chỉ cần cài thêm worker DeCo-VTON. Thay ba đường dẫn đầu vào bằng ảnh của bạn. Lệnh này không gọi OOT, Gemini hay Qwen.

```bash
bash scripts/setup.sh deco
bash scripts/run.sh scripts/check_gpu.py deco
bash scripts/run.sh scripts/try_deco.py P.png G.png mask.png --cloth-type upper --resolution 1024 --output outputs/deco.png
```

Để chạy offline, đặt các biến sau trước khi khởi động. Ví dụ này dùng VITON-HD 1024. Với checkpoint khác, thay tên thư mục con bằng `VITON-HD-512`, `DressCode-512` hoặc `DressCode-1024`.

```bash
export DECOVTON_MODEL_DIR=/models/DeCo-VTON      # chứa VITON-HD-1024/unet/
export DECOVTON_VAE=/models/sd-vae-ft-mse       # chứa config.json và trọng số VAE
export DECOVTON_SCHEDULER=/models/sd-inpainting  # chứa scheduler/scheduler_config.json
export HF_HUB_OFFLINE=1                         # áp dụng cho mọi worker Hugging Face
```

Muốn kiểm tra trên CPU sau khi cài UI, dùng lệnh dưới đây. Script tạo UNet và VAE nhỏ với trọng số ngẫu nhiên, chạy pipeline chính thức trên hai kích thước, kiểm tra seed và nền rồi dọn file tạm. Kết quả chỉ kiểm chứng đường chạy. Khi chuyển sang máy GPU, chạy lại `bash scripts/setup.sh deco` với bản CUDA phù hợp.

```bash
DECO_TORCH_BACKEND=cpu bash scripts/setup.sh deco
bash scripts/run.sh scripts/smoke_deco.py
```

## Môi trường và GPU

Mỗi worker chạy bằng `python -I`, nhận đường dẫn và tham số JSON. Mã nguồn của CatVTON và OOTDiffusion chỉ được thêm vào đường dẫn import của worker tương ứng. Không cài chung các file requirements. Dùng `CRAFTO_ENVS` để đổi thư mục mặc định `.venvs`. Nếu dùng môi trường đã có, đặt biến bên dưới thành đường dẫn tuyệt đối đến Python của từng môi trường. Biến đặt sẵn được ưu tiên.

| Thành phần | Python | Gói chính | Biến ghi đè |
|---|---|---|---|
| UI, Manager, Gemini | 3.12 | Gradio 5, google-genai | chạy bằng .venvs/ui/bin/python |
| Pose và Hands | 3.12 | MediaPipe 0.10.21, NumPy 1, OpenCV contrib | POSE_ENV_PYTHON |
| Phụ kiện | 3.12 | Ultralytics 8.4.240, Torch CPU, OpenCV | YOLO_ENV_PYTHON |
| DeCo-VTON | 3.12 | Torch 2.8, Diffusers 0.35.1, Transformers 4.46.3 | DECOVTON_ENV_PYTHON |
| CatVTON (tuỳ chọn) | 3.11 | Torch 2.4, Diffusers 0.25, Hub 0.25 | CATVTON_ENV_PYTHON |
| OOTDiffusion | 3.11 | Torch 2.4, Diffusers 0.24, ONNX Runtime 1.22.1 | OOT_ENV_PYTHON |
| Qwen Image Edit | 3.11 | Torch 2.8, Diffusers 0.35.2, bitsandbytes | HAND_ENV_PYTHON |

Trên máy NVIDIA hỗ trợ BF16, chạy thêm các lệnh sau khi chuẩn bị mã nguồn và checkpoint. Không cần nạp GPU để chạy lại đánh giá offline.

```bash
bash scripts/setup.sh gpu
export OOT_REPO_ROOT=/content/OOTDiffusion/run
export CRAFTO_LOW_VRAM=1
bash scripts/run.sh scripts/check_gpu.py
bash scripts/run.sh
```

- `setup.sh gpu` cài ba môi trường `deco`, `oot`, `edit`. DeCo-VTON mặc định dùng Torch cu128, có thể chọn `DECO_TORCH_BACKEND=cu126` hoặc `cu129` theo driver. Môi trường riêng giúp tách phiên bản thư viện, các worker vẫn dùng chung driver NVIDIA và VRAM.
- Chỉ khi muốn đối chứng CatVTON, chạy `bash scripts/setup.sh cat`, đặt `CATVTON_REPO_ROOT` đến thư mục mã nguồn rồi chạy `bash scripts/run.sh scripts/check_gpu.py cat`. CatVTON cần bản mã nguồn tương thích có `model/pipeline.py`, `model/cloth_masker.py` và `utils.py`. URL GitHub Zheng-Chong/CatVTON trong notebook cũ trả về 404 khi kiểm tra. Dùng bản lưu tin cậy của nhóm. Worker tải `zhengchong/CatVTON` và mô hình nền `booksforcharlie/stable-diffusion-inpainting` qua Hugging Face.
- [OOTDiffusion](https://github.com/levihsu/OOTDiffusion/tree/13ef0faba266cdde9febc8ad39be2395bbb89d9c) dùng thư mục **run**, với trọng số `levihsu/OOTDiffusion` ở gốc dự án OOT và `openai/clip-vit-large-patch14` trong `checkpoints/clip-vit-large-patch14`. Notebook có ô tải. Dùng HD cho áo trên và DC cho các loại khác. ONNX Runtime 1.16.2 của cấu hình cũ lỗi nạp thư viện trên máy Linux thử nghiệm. Bản 1.22.1 chạy được bước import.
- `HAND_EDIT_MODEL` mặc định là `ovedrive/qwen-image-edit-4bit`. Đặt `CRAFTO_LOW_VRAM=1` để bật VAE tiling cho DeCo-VTON và giải phóng worker GPU sau mỗi tác vụ, đổi lại phải nạp lại mô hình. Mặc định giữ tiến trình để dùng lại. `CRAFTO_WORKER_TIMEOUT` mặc định 900 giây, gồm cả tải trọng số. Dùng `CRAFTO_DEVICE` cho DeCo-VTON/CatVTON/Qwen, `OOT_DEVICE_ID` cho OOT. YOLOE mặc định dùng CPU.
- `scripts/check_gpu.py` có thể nhận tên riêng như `oot edit`. Công cụ kiểm tra import và CUDA, chưa kiểm tra trọng số hay khả năng sinh ảnh. Kiểm tra dung lượng ổ đĩa, VRAM, quyền truy cập và giấy phép từng mô hình trước khi chạy.
- Đặt `GEMINI_API_KEY` qua trình quản lý secret, hoặc `GEMINI_KEY_FILE` trỏ đến file JSON ngoài repo có trường `api_key`. Tuỳ chỉnh `GEMINI_MODEL` và `LLM_MODEL` theo tài khoản. Chỉ đọc khoá khi gọi S2. Thiếu khoá, lỗi API hoặc kế hoạch không hợp lệ sẽ giữ ảnh trước và báo cần xem lại.
- **Quyền riêng tư**. S2 gửi ảnh người, trang phục, ảnh hiện tại và ý định tới Gemini. Các baseline VLM cũng gửi ảnh. Chỉ dùng ảnh có sự đồng ý phù hợp. Ảnh, mask, prompt và báo cáo lưu trên ổ đĩa cho tới khi được xoá. Mặc định chỉ lắng nghe cục bộ. Tránh mở `--share` cho dịch vụ có thể dùng khoá hoặc GPU của bạn.

## Quyết định và ngưỡng

Các giá trị khởi tạo nằm ở `agents/signals.py`. Cần hiệu chỉnh bằng validation độc lập trước khi báo cáo kết quả.

1. Trừ trung điểm hông, chia độ dài từ hông đến trung điểm vai, tính cosine trên giao các mốc có visibility ≥ 0,50. Thiếu mốc neo hoặc thân dài bằng 0 trả về null. Chọn điểm cao hơn, hoà ưu tiên ứng viên thứ nhất (mặc định DeCo-VTON). Δ là chênh lệch tuyệt đối. Nếu thiếu một điểm, Δ là null và Manager đánh dấu nghi ngờ.
2. Ghép tay theo khoảng cách cổ tay. Worker đọc `hand_presence_score` từ đồ thị CPU của MediaPipe 0.10.21, ghép với 21 mốc theo timestamp của từng tay. Điểm này đo độ tin cậy có tay trong vùng ảnh. Không dùng điểm phân loại trái/phải. Với mỗi cặp, lấy `q = max(1 − min(p_gốc, p_mới), độ_lệch_đốt)`. Độ lệch là giá trị lớn nhất của `|a − b| / max(a, b)` trên 15 tỉ lệ độ dài đốt 3D đã chuẩn hoá theo từng ngón. Đốt có cả hai tỉ lệ bằng 0 được đánh dấu nghi ngờ tối đa. Tay không ghép được, thiếu điểm hiện diện hoặc thiếu mốc có q = 1.
   - Đối chiếu với Pose trên ảnh hiện tại. Mỗi bên cần cổ tay và ít nhất một mốc ngón nằm trong khung, đạt ngưỡng visibility. Nếu số tay này vượt số tay Hands nhận được, ghi `missing_landmarks` và đặt `max_q = 1` để yêu cầu kiểm tra.
   - Nếu cả hai ảnh đều không phát hiện tay và Pose cũng không cho thấy tay trong khung, `max_q = null` (thiếu bằng chứng). Trường hợp này không tự kích hoạt S2. Điểm q chỉ dùng để sàng lọc. Khi lên S2, Gemini xem ảnh để phân biệt biến dạng với che khuất tự nhiên. Planner chỉ được dùng `hand_edit` nếu VLM trả về `distorted=true`.
3. YOLOE-26L xét ring, watch, bracelet, necklace. Ghi số lượng, confidence và IoU của hợp mask từng lớp so với ảnh gốc sau resize. Chỉ tự dán khi mọi detection gốc của lớp đạt 0,60, đích không thấy ở ngưỡng 0,15 và có mask. Nếu chỉ mất một trong nhiều món, độ tin cậy ở vùng giữa hai ngưỡng, hoặc vùng quanh mask thay đổi nhiều, S2 xem xét. Phép thử che khuất dùng sai khác tuyệt đối trung bình trên từng kênh RGB ngoài mask trong hộp mở rộng, ngưỡng 35/255. Đây là heuristic, có thể bỏ sót che khuất hoặc sai lệch vị trí. Không tự dán trước khi xem xét ý định người dùng.
4. Chuyển S2 khi pose < 0,95, Δ < 0,005, thiếu điểm, q > 0,45, phụ kiện mơ hồ hoặc có yêu cầu chưa xác nhận. Sau sửa, kiểm lại ảnh mới bằng S1 và tính lại pose. Δ chỉ xét lúc chọn ứng viên vì cặp ban đầu không đổi. Không dán lại món VLM xác định bị che. Nếu S2 xác nhận ảnh hiện tại đã đạt và không sửa, vòng lặp dừng. Một lệnh sửa không chứng minh ý định đã được đáp ứng. Nên chọn K ≥ 2 để còn lượt xác nhận sau sửa.
5. K chặn số vòng S2, kể cả lượt gặp lỗi. Mỗi vòng có thể gồm VLM, Planner và sửa bằng Qwen hoặc mask. Bộ đếm API tính riêng số lần gọi SDK, kể cả thử lại. **Luôn S2** bắt buộc vào vòng đầu khi K > 0 rồi kiểm lại bằng S1. Đây là đối chứng cùng kiến trúc mới, không tái hiện nguyên trạng Manager LLM cũ. **Chỉ S1** và K=0 không gọi API. Nếu còn tín hiệu khi hết ngân sách, báo cáo có `needs_review=true`.

## Thí nghiệm dùng chung ứng viên

Sau khi đổi YOLOE hoặc cách chấm tay, chạy lại `collect` trên các ứng viên đã lưu. Replay chỉ dùng tín hiệu có sẵn. `report.json` ghi tên checkpoint phụ kiện và phiên bản chấm tay trong `models` để tránh trộn dữ liệu trước và sau khi nâng cấp.

Chuẩn bị JSONL, mỗi dòng một mẫu. Chỉ dùng một trong hai khoá `decovton` hoặc `catvton` cùng với `oot`. Với ảnh đã sinh, đặt đúng `deco_dataset` và `deco_resolution` của lần sinh. Báo cáo CatVTON cũ vẫn đọc được. Không trộn hai loại bộ sinh trong một lần replay. Tách riêng validation và test, paired và unpaired, từng bộ dữ liệu. Nhãn `needs_fix` tuỳ chọn áp dụng cho ảnh sau S1, do người hoặc giám khảo độc lập cung cấp.

```json
{"id":"001","person":"P.png","cloth":"G.png","decovton":"deco.png","deco_dataset":"vitonhd","deco_resolution":1024,"oot":"oot.png","cloth_type":"upper","split":"validation","needs_fix":true}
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
