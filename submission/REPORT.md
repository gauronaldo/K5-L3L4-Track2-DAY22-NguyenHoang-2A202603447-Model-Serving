# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: gauronaldo (1 người) · Máy: desktop AMD Ryzen 5 7500F (6 nhân), 32 GB RAM, NVIDIA GeForce RTX 4060 8 GB (driver 580.88), Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254, bản dựng sẵn win-cuda-12.4-x64), llama-server
Model: Qwen3-8B (model của đề): Q4_K_M, Q8_0 (Qwen/Qwen3-8B-GGUF) và BF16 (unsloth/Qwen3-8B-GGUF, dùng làm base) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server (llama.cpp b12977) với **Qwen3-8B-Q4_K_M**, **`-np 4` và KV cache q8_0** (`-c 16384 -ctk q8_0 -ctv q8_0 -fa on`), prompt đặt khối system + tool cố định ở đầu. Ở SLO TTFT p95 ≤ 2 s, cấu hình này có knee **3,034 req/s** và goodput 2,24 req/s; ITL p50 vẫn chỉ 28–41 ms. Q4_K_M qua gate với cả KV f16 lẫn KV q8_0: mean KLD 0,0128, top-1 90,88 %, 24/30 câu tiếng Việt (bằng BF16). Nếu không muốn dùng KV q8_0 thì chọn `-np 2` với KV f16: knee 1,517 req/s. Không nên dùng `-np 4` với KV f16 trên card 8 GB này: KV 2,3 GB đẩy 5/37 layer sang CPU và knee rơi về 0,91 req/s. Q8_0 cũng qua gate nhưng không vừa VRAM, decode chỉ 13,6 t/s so với 44,6 t/s của Q4_K_M, nên không chọn.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M (qua gate; KV cache q8_0) | `results/quant.json`, `results/quant_kvq8.json` |
| Số slot (-np) | 4 (KV q8_0) · phương án KV f16: 2 | `results/sweep_kvq8.json` · `results/sweep.json` |
| Knee dưới SLO (req/s) | 3,034 (KV q8_0, `-np 4`) · 1,517 (KV f16, `-np 2`) | `results/sweep_kvq8.json` · `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức (`servekit/kv.py`): bytes/token = 2 (K và V) × layers × kv_heads × head_dim × số byte mỗi phần tử. Hàm từ chối config MLA, hybrid và sliding window thay vì trả số sai.

| Config | layers × kv_heads × head_dim | B/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|
| Qwen3-0.6B, Qwen3-1.7B | 28 × 8 × 128 | 114.688 | 448 |
| Qwen3-4B, Qwen3-8B | 36 × 8 × 128 | 147.456 | 576 |
| Qwen3-14B | 40 × 8 × 128 | 163.840 | 640 |

Đối chiếu với llama-server (Qwen3-8B-Q4_K_M, `-c 4096 -np 1 -v`, đọc dòng `llama_kv_cache: size = …` lần cấp phát thật, bỏ lượt "fit" 0,00 MiB):

| KV type | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---|---|---|
| f16 | 576,00 | 576,00 | 0,00 % |
| q8_0 (34 byte / 32 phần tử) | 306,00 | 306,00 | 0,00 % |
| q4_0 (18 byte / 32 phần tử) | 162,00 | 162,00 | 0,00 % |

Lệch 0 % vì Qwen3 dùng attention chuẩn (GQA 8 KV head): không có sliding window hay layer tuyến tính, và llama.cpp cấp đúng `-c` ô cho một slot. Thêm một lần kiểm khi đọc log `-np 4 -c 16384`: server chia KV thành 1984 MiB trên GPU và 320 MiB trên CPU, tổng 2304 MiB, đúng bằng 4 × 576. Con số này dẫn tới phát hiện ở mục 4.

## 2 · Thứ tự prompt

**Dự đoán (ghi 08/12/2026, trước khi chạy):** A chỉ phải tính lại phần giờ + câu hỏi (~40 token), B phải tính lại cả ~3.000 token mỗi lượt. Với GPU rời, prefill nhanh hơn M4 nhiều nên chúng tôi đoán A ≈ 50–100 ms, B ≈ 1–1,5 s (B chậm hơn ~15 lần, ít hơn mức 50 lần của máy GV). `--cache-reuse 256` không cứu B (README đã nói lý do; chúng tôi muốn kiểm bằng `cache_n`).

**Kết quả** (20 lượt mỗi biến thể, `-np 1`, `-c 8192`, Q4_K_M; có một lượt warm-up không tính):

| Biến thể | TTFT trung vị | min–max | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|---|
| A · reuse 0 | **39 ms** | 37–45 ms | 42,5 | 2.990 |
| B · reuse 0 | **1467 ms** | 1441–1506 ms | 3.018,5 | 14 |
| B · reuse 256 | **1443 ms** | 1387–1466 ms | 3.018,5 | 14 |

B chậm hơn A khoảng 37 lần. `cache_n` cho thấy lý do: với B, chỉ 14 token đầu (phần mở đầu trước con số giờ) khớp cache. Giờ đổi thì mọi token sau đó phải tính lại, khoảng 3.018 token mỗi lượt, tức ~2.050 token/s prefill. `--cache-reuse 256` không đổi `cache_n` (vẫn 14). Như README giải thích, vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt.

Thí nghiệm `--trim-demo` (prompt mới bỏ một ghi chú ở đầu thay vì đổi một token):

| reuse | request | TTFT | prompt_n | cache_n |
|---|---|---|---|---|
| 0 | cũ: có ghi chú | 1464 ms | 3052 | 0 |
| 0 | mới: bỏ ghi chú | 1446 ms | 3000 | 3 |
| 256 | cũ: có ghi chú | 1354 ms | 3052 | 0 |
| 256 | mới: bỏ ghi chú | **127 ms** | 1 | 3002 |

Đây mới là việc `--cache-reuse` làm được: khi prompt mới cắt bớt một đoạn, server dịch KV phần còn lại và chỉ tính 1 token.

So với dự đoán: B đúng khoảng (1,47 s nằm trong 1–1,5 s), A còn nhanh hơn đoán (39 ms so với 50–100 ms), nên tỉ lệ là ~37 lần chứ không phải ~15 lần. Chúng tôi đánh giá thấp mức prefill ~40 token và decode token đầu trên GPU rẻ đến đâu. Kết luận cho thiết kế: giờ và mọi thứ thay đổi theo lượt phải nằm **sau** khối system + tool.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 20:07; lần đo quant đầu tiên là BF16, xong lúc 21:39): mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 7 điểm % so với bản 16 bit. Lý do: trợ lý gọi tool và trả mã đơn/biển số nên phải bám sát bản 16 bit; với 30 task, ±1 câu (3,3 điểm) là nhiễu, nên chấp nhận tụt tối đa 2 câu.

Base logits do chúng tôi tự tính từ Qwen3-8B-BF16 (sha256 khớp Hugging Face) bằng `llama-perplexity --kl-divergence-base`, 8 chunk × 512 token trên `data/logix/kld_text.txt`, file 620 MB, PPL(base) 4,71. Mọi bản đều dùng cùng `-c 512`, 8 chunk. Tốc độ đo bằng `llama-bench` pp512 / tg128 với 5 lần lặp. Số layer trên GPU lấy theo `llama-fit-params`, tức đúng số llama-server tự chọn (xem "Thay đổi trong starter").

| Bản | GiB | Layer trên GPU | tg128 t/s | pp512 t/s | mean KLD | KLD p99 | top-1 % | PPL(Q)/PPL(base) | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B-Q4_K_M | 4,68 | 37/37 | **44,6 ± 0,0** | 2327 ± 36 | 0,0127 | 0,148 | 90,88 | 1,014 | 24 | qua |
| Qwen3-8B-Q4_K_M + KV q8_0 | 4,68 | 37/37 | 42,2 ± 1,2 | 2285 ± 24 | 0,0128 | 0,152 | 90,88 | 1,014 | 24 | qua |
| Qwen3-8B-Q8_0 | 8,11 | 25/37 | 13,6 ± 0,2 | 1212 ± 15 | 0,0006 | 0,006 | 97,06 | 1,002 | 23 | qua |
| Qwen3-8B-BF16 (base, mốc cửa 3) | 15,26 | 12/37 | 4,7 ± 0,0 | 464 ± 8 | 0 | 0,00004 | 100 | 1,000 | 24 | (mốc) |

Cả ba bản qua gate. Riêng Q4_K_M qua cửa 1 **sát nút**: top-1 90,88 % so với ngưỡng 90 %. Mean KLD (0,0127) thì còn xa ngưỡng 0,05. Q8_0 kém BF16 một câu tiếng Việt, Q4_K_M bằng BF16; chênh ±1 câu nằm trong nhiễu của 30 task. KV q8_0 gần như không đổi phân phối: KLD tăng từ 0,0127 lên 0,0128, top-1 và điểm tiếng Việt giữ nguyên. Vì vậy cấu hình khuyến nghị vẫn qua gate.

**Quant tăng tốc pha nào?** Trên máy này, cả hai pha đều nhanh lên, nhưng vì hai lý do khác nhau:
- Trên GPU, khác biệt chủ yếu đến từ việc model có vừa 8 GB VRAM hay không. Q4_K_M nằm trọn trên GPU; Q8_0 và BF16 phải để 12 và 25 layer trên CPU. Vì thế Q4_K_M nhanh gấp 3,3 lần Q8_0 ở decode và gấp 1,9 lần ở prefill. Không thể so Q4_K_M và Q8_0 cùng nằm trọn trên GPU, vì Q8_0 không vừa.
- Để tách hiệu ứng quant khỏi hiệu ứng offload, chúng tôi đo thêm cả hai trên cùng thiết bị (`results/bench_device.json`, 3 lần lặp). Trên CPU thuần (`-dev none`): Q4_K_M đạt tg 10,6 ± 0,1 so với 6,0 ± 0,6 t/s của Q8_0, và **pp 60,5 ± 1,2 so với 24,8 ± 1,6 t/s**. Với `-ngl 0` nhưng còn GPU, llama.cpp đẩy batch prefill sang GPU và phải copy trọng số qua PCIe: pp 810,7 so với 573,8 t/s.
- Như vậy nhận định "quant tăng tốc decode, không tăng tốc prefill" **không đúng trên máy này**. Decode nhanh lên đúng như lý thuyết, vì decode bị giới hạn bởi băng thông nên ít byte hơn là nhanh hơn. Prefill cũng nhanh lên: trên Zen 4, kernel Q4_K của llama.cpp nhanh hơn Q8_0, và khi prefill phải copy trọng số qua PCIe thì file nhỏ hơn cũng copy nhanh hơn. Nhận định của README đúng với máy có bộ nhớ hợp nhất và prefill thuần tính toán, như Apple M4.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và dự đoán (ghi 08/12/2026, trước khi chạy):** TTFT p95 ≤ 2 s, ITL ≤ 100 ms (mặc định của đề, hợp với người dùng là điều phối viên đang chờ câu trả lời). Decode của 8B trên GPU rời bị giới hạn bởi băng thông VRAM, nên gộp nhiều slot vào một batch gần như miễn phí: chúng tôi đoán `-np 4` cho knee cao nhất, khác với máy GV (`-np 2`).

**Cách đo:** open-loop Poisson, 20 request mỗi mức rate, cùng seed 22 cho mọi mức và mọi `-np`. Rate tự chọn theo 0,5–3 × tốc độ phục vụ của một request chạy một mình (0,82 s). Mỗi request ~3.030 token prompt (prefix chung) và đúng 32 token output (`ignore_eos`). `-c = 4096 × -np`. Mỗi slot được warm-up trước để prefix nằm sẵn trong cache. Knee là rate cao nhất có p95 TTFT ≤ 2 s và hàng chờ không dài ra.

KV f16 (`results/sweep.json`), p95 TTFT (s) theo rate (req/s); ô in nghiêng là mức có hàng chờ đang dài ra:

| -np | 0,607 | 0,910 | 1,214 | 1,517 | 1,820 | 2,427 | 3,034 | Knee | Goodput max | ITL p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,28 | 1,74 | 2,84 | *4,93* | *5,94* | | | **0,91** | 0,87 | 25–27 ms |
| 2 | 0,78 | 0,78 | 1,13 | 1,53 | 2,63 | *4,07* | *5,56* | **1,517** | 1,32 | 27–34 ms |
| 4 | 0,35 | 1,09 | 2,45 | *2,77* | *3,59* | | | **0,91** | 0,91 | 55–81 ms |

Kết quả trái dự đoán: với KV f16, `-np 4` **tệ hơn** `-np 2`, knee rơi về 0,91 req/s, ngang `-np 1`. Ngay cả khi chỉ có một request, ITL đã 55 ms thay vì 25 ms. Lý do không phải giới hạn tính toán mà là bộ nhớ. Ở `-c 16384`, KV f16 cần 2304 MiB, bước "fit" của llama.cpp giữ lại 1 GiB VRAM trống, nên chỉ đặt 32/37 layer lên GPU và để 320 MiB KV trên CPU (`results/logs/fitcheck-np4.log`). Còn `-np 2` (`-c 8192`, KV 1152 MiB) vẫn nằm trọn 37/37 layer trên GPU.

Vì vậy chúng tôi chạy thêm phần tuỳ chọn: KV q8_0 (`results/sweep_kvq8.json`, cùng các mức rate):

| -np (KV q8_0) | 0,607 | 0,910 | 1,214 | 1,517 | 1,820 | 2,427 | 3,034 | 3,641 | Knee | Goodput max | ITL p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0,67 | 0,81 | 1,00 | 1,40 | 1,81 | *3,51* | *4,52* | | **1,82** | 1,47 | 27–32 ms |
| 4 | 0,16 | 0,27 | 0,34 | 0,34 | 0,76 | 0,88 | 1,37 | *1,83* | **3,034** | 2,24 | 28–41 ms |

Với KV q8_0, 4 slot cần 1224 MiB, nên cả model và KV nằm trọn trên GPU. Lúc đó dự đoán ban đầu mới đúng: batch 4 slot gần như miễn phí ở decode, và knee tăng gấp đôi so với `-np 2` f16. Ở mức 3,641 req/s, p95 (1,83 s) vẫn dưới SLO nhưng hàng chờ đang dài ra, nên không tính là knee. Giá của việc thêm slot là ITL: từ 25 ms (`-np 1`) lên 36–41 ms (`-np 4` q8_0) khi tải cao, vẫn xa ngưỡng 100 ms. Với KV f16 ở `-np 4`, ITL lên 81 ms vì phần model chạy trên CPU.

![Knee](../results/sweep.svg)

![Knee với KV q8_0](../results/sweep_kvq8.svg)

## Giới hạn

- **Một máy, một lần chạy mỗi cấu hình sweep.** 20 request mỗi mức nên p95 chính là giá trị thứ 19. Răng cưa kiểu GV gặp vẫn có thể xảy ra; knee 3,034 và 1,517 nên coi là ±1 mức rate. Máy là desktop có quạt, nhưng vẫn chạy Windows với app nền: Docker Desktop đã dừng container, GPU vẫn giữ ~1 GB VRAM cho màn hình. Trong suốt sweep KV q8_0 (khoảng 21:52–21:59), file Q8_0 vẫn đang tải ở nền (tốn mạng và đĩa, không dùng GPU). Sweep KV f16 thì không có tác vụ nặng nào chạy song song.
- **Kết luận về `-np` gắn với card 8 GB.** Trên GPU nhiều VRAM hơn, `-np 4` với KV f16 sẽ không bị đẩy layer sang CPU. Ngưỡng chừa 1 GiB của bước fit là mặc định của b12977; đổi phiên bản hoặc cờ `-fit` thì số layer có thể khác.
- **Tải tổng hợp.** Output cố định 32 token, mọi request dùng chung prefix đã nằm trong cache. Trợ lý thật trả lời dài hơn, nên phần decode chiếm nhiều thời gian hơn; với prefix khác nhau (`--prefix unique`) thì knee sẽ thấp hơn nhiều, vì mỗi request trả ~1,5 s prefill. Chúng tôi chưa đo trường hợp đó.
- **Gate.** Tập KLD nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh). Q4_K_M qua cửa 1 chỉ hơn ngưỡng 0,88 điểm %, nên một tập lớn hơn có thể cho kết quả khác; nên đo lại với tập lớn hơn trước khi ship. 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn. Cửa 2 (context dài) chưa đo, mà KV q8_0 là thứ dễ ảnh hưởng nhất ở context dài.
- **Base logits tự tính** từ bản BF16 của unsloth (cùng tokenizer Qwen3), không phải file của GV. Do ổ đĩa không đủ chứa cả ba bản cùng lúc, BF16 được đo trước rồi xoá, và dòng BF16 được gộp vào bảng qua `--include results/quant_bf16.json` (cùng base logits, cùng phiên bản llama.cpp).

## Thay đổi trong starter (để người khác chạy lại được)

- `servekit/server.py`: trên Windows, `Popen.send_signal(SIGINT)` ném `ValueError`, nên đổi sang `terminate()`; tìm cả `llama-server.exe` trong `LLAMA_BIN_DIR`.
- `steps/_common.py`: ghi CPU, RAM và GPU khi chạy trên Windows.
- `steps/3_quant.py`: `llama-bench` dùng số layer GPU do `llama-fit-params` chọn, vì mặc định `-ngl 99` không nạp được BF16/Q8_0 vào 8 GB VRAM. Thêm `--kv-type`, `--include` và `--out`.
- `steps/4_sweep.py`: thêm `--kv-type` và `--out` cho phần tuỳ chọn KV q8_0.
- Lệnh chạy lại: `python steps/1_kv.py --model models/Qwen3-8B-Q4_K_M.gguf --config data/configs/Qwen3-8B.json --cache-types f16 q8_0 q4_0`; `python steps/2_prompt_order.py --model models/Qwen3-8B-Q4_K_M.gguf --trim-demo`; `python steps/3_quant.py --models models/Qwen3-8B-Q4_K_M.gguf models/Qwen3-8B-Q8_0.gguf --kld-base models/Qwen3-8B-BF16-base.kld --include results/quant_bf16.json`; `python steps/4_sweep.py --model models/Qwen3-8B-Q4_K_M.gguf --np 1 2 4`; `python steps/4_sweep.py --model models/Qwen3-8B-Q4_K_M.gguf --np 2 4 --kv-type q8_0 --out sweep_kvq8 --rates 0.607 0.91 1.214 1.517 1.82 2.427 3.034 3.641`.

## Khai báo sử dụng AI

Có dùng trợ lý AI (Claude) để hỗ trợ sửa starter cho chạy được trên Windows và rà soát cách trình bày báo cáo. Mọi số liệu đều đo trên máy nêu ở đầu; kết luận được đối chiếu lại với `results/`.
