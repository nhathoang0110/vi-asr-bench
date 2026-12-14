<div align="center">

# vi-asr-bench

**Bộ đánh giá tái lập được cho nhận dạng giọng nói tiếng Việt**

[English](README.md) · **Tiếng Việt**

[![License: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Test sets: 14](https://img.shields.io/badge/test%20sets-14-orange)
![Systems: 28](https://img.shields.io/badge/systems%20re--run-31-orange)

</div>

Mọi model được chấm bằng một lệnh, trên cùng bộ test, cùng audio 16 kHz và cùng bộ chuẩn hóa văn bản. Mã chấm điểm, định nghĩa suite và văn bản luật được cố định bằng mã băm, nên mỗi con số trong bảng đều truy ngược được về đúng đoạn mã đã tạo ra nó.

- **Bảng xếp hạng:** [results/tables/vi-asr-suite-v1.md](results/tables/vi-asr-suite-v1.md): 31 hệ thống (model mở và API thương mại), cả offline lẫn streaming, chấm theo luật phiên bản 1.2.
- **Luật:** [docs/benchmark-rules.md](docs/benchmark-rules.md): chuẩn hóa, cách chấm, hạng model, phép kiểm streaming và quy định dùng tập test.
- **Bản chép lời:** kết quả từng câu của mọi hệ thống nằm ở `results/hyps/`, nên chấm lại được cả bảng mà không cần chạy model nào.

## Mục lục

- [Bộ test](#bộ-test)
- [Cách chấm](#cách-chấm)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Chạy một model](#chạy-một-model)
- [Thêm một model](#thêm-một-model)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Giấy phép](#giấy-phép)

## Bộ test

Suite `vi-asr` gồm 14 tập test công khai, gộp thành 11 đơn vị tính điểm, chia hai nhóm.

| Nhóm | Đơn vị | Tập test | Số câu | Giấy phép |
|:---:|---|---|---:|---|
| A | `bud500` | [Bud500](https://huggingface.co/datasets/linhtran92/viet_bud500) | 7.500 | CC BY-NC-SA 4.0 |
| A | `cv17` | [Common Voice 17](https://huggingface.co/datasets/fsicoli/common_voice_17_0) | 1.274 | CC0 1.0 |
| A | `fleurs` | [FLEURS](https://huggingface.co/datasets/google/fleurs) | 857 | CC BY 4.0 |
| A | `gigaspeech2` | [GigaSpeech 2](https://huggingface.co/datasets/speechcolab/gigaspeech2) | 4.422 | Apache 2.0; có gate, điều khoản chỉ cho nghiên cứu phi thương mại |
| A | `lsvsc` | [LSVSC](https://huggingface.co/datasets/doof-ferb/LSVSC) | 5.683 | CC BY 4.0 (theo bản sao) |
| A | `phoaudiobook` | [PhoAudiobook](https://huggingface.co/datasets/thivux/phoaudiobook) | 383 | chỉ nghiên cứu và giáo dục, cấm phân phối lại |
| A | `vimd` | [ViMD](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset) | 2.026 | CC BY-NC-ND 4.0 |
| A | `vivos` | [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | 760 | CC BY-NC-SA 4.0 |
| B | `vietmed` | [VietMed](https://huggingface.co/datasets/leduckhai/VietMed) (y tế) | 3.437 | MIT |
| B | `domain-block` | g-group [công nghệ](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test), [tài chính](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-finance-test), [giáo dục](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-edu-test), [hành chính công](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-pubadmin-test) | 2.047 | CC BY-NC 4.0 |
| B | `speech-massive` | [Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test) (câu lệnh cho trợ lý ảo) | 2.974 | CC BY-NC-SA 4.0 |

**Nhóm A** là tám tập test công khai phổ biến. **Nhóm B** là giọng nói ngoài miền và chuyên ngành; bốn tập chuyên ngành của g-group gộp thành một đơn vị (cộng tổng lỗi của cả bốn). Điểm của một nhóm là trung bình WER các đơn vị trong nhóm, và chỉ được tính khi đơn vị nào cũng có kết quả.

Suite `vi-asr-dev` gồm các tập dev tương ứng, dùng trong quá trình phát triển model.

## Cách chấm

- **Chuẩn hóa.** Tham chiếu và đầu ra của model đi qua cùng một bộ chuẩn hóa: Unicode NFC, chữ thường, chữ số đổi thành chữ tiếng Việt theo quy tắc cố định, mọi ký tự không phải chữ cái thành khoảng trắng, thống nhất vị trí dấu thanh, và gộp các cách đọc số tương đương.
- **WER theo âm tiết.** Đơn vị đếm là âm tiết. WER của một tập là tổng lỗi chia tổng âm tiết tham chiếu. Mỗi kết quả có hai cách tính: `full` (mọi câu) và `digit_free` (chỉ những câu mà tham chiếu không có chữ số).
- **Giải mã.** Model mở dùng cách giải mã mặc định của tác giả, không dùng mô hình ngôn ngữ ngoài. API thương mại là mốc tham chiếu.
- **Phép kiểm streaming.** Một model chỉ được tính là streaming khi `vi_asr_bench/probe_streaming.py` cho thấy đầu ra ở mỗi chunk không bao giờ phụ thuộc vào audio chưa tới. Mỗi model được kiểm ở cỡ chunk mà tác giả phát hành.
- **Khoảng tin cậy.** `eval.py --compare` chạy bootstrap cặp đôi trên hiệu trung bình nhóm (10.000 lượt, lấy mẫu theo người nói hoặc bản ghi khi manifest có thông tin này).
- **Trùng nguồn train.** `suites/train-overlap.yaml` ghi lại, theo model card của chính từng model, những nguồn test mà model đó đã train. Bảng đánh dấu các ô đó bằng †; dấu này không bao giờ thay đổi điểm số.

## Bắt đầu nhanh

```bash
git clone https://github.com/nhathoang0110/vi-asr-bench
cd vi-asr-bench
pip install -e ".[data,dev]"
pytest
```

Harness không phân phối lại audio hay nhãn tham chiếu. Script dưới đây tải từng tập từ nguồn gốc theo đúng revision đã cố định, chuyển audio về FLAC mono 16 kHz và tạo `manifest.jsonl`:

```bash
export VI_ASR_BENCH_DATA=/đường/dẫn/dữ-liệu      # mặc định: ./data
python scripts/download_test_sets.py --suite vi-asr
python scripts/download_test_sets.py --suite vi-asr --only fleurs vivos
```

Bốn tập yêu cầu cấp quyền truy cập trên Hugging Face (Bud500, GigaSpeech 2, PhoAudiobook, Speech-MASSIVE test): bấm chấp nhận điều khoản trên trang của từng dataset, rồi đăng nhập bằng `hf auth login`.

Chấm lại các bản chép lời đã công bố (cần tải dữ liệu tham chiếu trước):

```bash
python eval.py --suite vi-asr --rescore-only                  # cả bảng
python eval.py --suite vi-asr --compare model-a model-b       # khoảng tin cậy bootstrap theo cặp
python check_win_rule.py --model <model-id>                   # luật của hạng, theo docs/benchmark-rules.md
```

Giấy phép của PhoAudiobook cấm phân phối lại văn bản, nên với tập này harness chỉ công bố số lỗi từng câu ở `results/errors/`. Bảng vẫn dựng lại được từ các file này.

## Chạy một model

Mỗi model có một adapter trong `vi_asr_bench/adapters/` và một môi trường Python riêng, cài từ file lock có mã băm từng gói trong `envs/`:

```bash
scripts/setup_adapter_env.sh phowhisper
scripts/run_model.sh phowhisper-large --suite vi-asr
python eval.py --model phowhisper-large --suite vi-asr --rescore-only
```

Nếu lượt chạy bị ngắt, chạy lại cùng lệnh để tiếp tục: những câu đã có kết quả sẽ được bỏ qua.

> [!NOTE]
> `scripts/setup_adapter_env.sh` cần [uv](https://docs.astral.sh/uv/). Các file lock được khóa cho Linux x86_64 (manylinux_2_28), Python 3.12 và CUDA 12.6. Trên nền tảng khác, cài harness và gói của model vào một môi trường riêng.

### Eliana-ASR

```bash
scripts/setup_adapter_env.sh eliana
scripts/run_model.sh eliana-asr-2.0-vi --suite vi-asr --mode offline
scripts/run_model.sh eliana-asr-2.0-vi --suite vi-asr --mode streaming-0.48
```

Thay `eliana-asr-2.0-vi` bằng `eliana-asr-1.0-vi` để chạy bản đầu tiên.

Adapter `vi_asr_bench/adapters/eliana.py` dùng gói [`eliana-asr`](https://pypi.org/project/eliana-asr/) (2.0.0, đọc được cả hai bản) và trọng số đã phát hành theo revision Hugging Face đã ghim; đây là cách công khai để tái lập các hàng của Eliana. Kết quả Eliana đã công bố được chấm từ checkpoint xuất ra, mà `model.safetensors` của bản phát hành đóng gói lại không mất mát (đã so từng tensor), cùng cách cắt audio dài 28 giây và cùng mặt nạ chunk 0,48 giây. Toàn bộ suite chưa được chạy lại qua adapter công khai.

Nhật ký chấm test (luật, mục 11): các tập test của Eliana được chấm đúng một lần.

| Ngày | Chế độ | Checkpoint | Lý do |
|---|---|---|---|
| 2026-12-02 | offline, streaming-0.48 | Eliana-ASR-1.0-vi: checkpoint xuất ra mà `model.safetensors` của bản phát hành đóng gói lại không mất mát | chấm bản phát hành, sau khi cấu hình và checkpoint đã được chọn trên suite dev |
| 2026-12-14 | offline, streaming-0.48 | Eliana-ASR-2.0-vi: checkpoint xuất ra mà `model.safetensors` của bản phát hành đóng gói lại không mất mát, kèm mức phạt blank trong `config.json` | chấm bản phát hành, sau khi cấu hình, checkpoint và mức phạt blank đã được chọn trên suite dev |

## Thêm một model

1. Viết một lớp kế thừa `vi_asr_bench.adapters.base.Adapter` với đúng một phương thức:
   `transcribe_waveforms(waveforms, sample_rate=16000, streaming_chunk_s=None) -> list[str]`.
   Khai báo `param_count`, và `supports_streaming = True` nếu model có chế độ streaming chính thức.
2. Đăng ký model trong `vi_asr_bench/adapters/__init__.py`, thêm `envs/<tên>.in` và tạo file lock (lệnh nằm ở đầu `scripts/setup_adapter_env.sh`).
3. Với model có streaming, chạy phép kiểm streaming tiêu chuẩn trước khi chấm cả suite:
   `scripts/run_model.sh --probe <model-id> --chunk 0.48`.

Bộ chuẩn hóa, cách chấm, định nghĩa suite và văn bản luật được cố định bằng mã băm trong `suites/FROZEN.sha256` (kiểm bằng `python scripts/compute_frozen_hash.py --check`). Thêm model không được làm thay đổi các file này.

## Cấu trúc thư mục

```text
eval.py                     chạy và/hoặc chấm một suite
check_win_rule.py           kiểm luật của hạng cho một model
docs/benchmark-rules.md     văn bản luật
suites/                     định nghĩa suite, thành viên hạng, cờ trùng nguồn train, mã băm cố định
vi_asr_bench/               bộ chuẩn hóa, cách chấm, phép kiểm streaming, adapter
envs/                       phụ thuộc của từng adapter và file lock có mã băm
scripts/                    tải dữ liệu, dựng môi trường adapter, dựng bảng
results/hyps/               bản chép lời từng câu của mọi hệ thống
results/errors/             số lỗi từng câu (PhoAudiobook)
results/streaming-probe/    kết quả phép kiểm streaming
results/tables/             bảng xếp hạng
```

## Giấy phép

Mã nguồn của harness phát hành theo [Apache License 2.0](LICENSE). Giấy phép này chỉ áp dụng cho mã nguồn: audio và nhãn tham chiếu của từng tập test thuộc giấy phép của bộ dữ liệu gốc, và harness không phân phối lại chúng. Đầu ra của các model trong `results/` được công bố cho mục đích đánh giá và nghiên cứu.
