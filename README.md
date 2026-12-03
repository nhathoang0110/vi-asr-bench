# vi-asr-bench

Bộ công cụ (harness) đánh giá có tính tái lập cho các mô hình nhận dạng giọng nói tiếng Việt: mọi model đều được chấm bằng một lệnh, trên cùng bộ test, cùng audio đầu vào và cùng bộ chuẩn hóa văn bản.

Luật chấm đầy đủ nằm ở [docs/benchmark-rules.md](docs/benchmark-rules.md). Bảng kết quả của 28 hệ thống nằm ở [results/tables/vi-asr-suite-v1.md](results/tables/vi-asr-suite-v1.md).

## English overview

`vi-asr-bench` is a reproducible evaluation harness for Vietnamese speech recognition. Every model is run on the same 16 kHz audio of the same test sets and scored with the same text normaliser, with WER counted per syllable. Streaming models are also checked with a look-ahead probe, so a model only counts as streaming if its output never depends on audio that has not arrived yet.

- Suite `vi-asr`: 14 public test sets in 11 scoring units. Group A is 8 common public test sets; Group B is VietMed, four domain test sets scored as one unit, and Speech-MASSIVE.
- Results for 28 systems, re-run with this harness: [results/tables/vi-asr-suite-v1.md](results/tables/vi-asr-suite-v1.md). Per-utterance transcripts are in `results/hyps/` (PhoAudiobook only has per-utterance error counts in `results/errors/`, because its licence forbids redistributing the text).
- Rules (in Vietnamese): [docs/benchmark-rules.md](docs/benchmark-rules.md).

```bash
pip install -e ".[data,dev]"
python scripts/download_test_sets.py --suite vi-asr      # needed before any scoring
python eval.py --suite vi-asr --rescore-only              # rescore the published transcripts
scripts/setup_adapter_env.sh eliana                       # needs uv; see the note on lock files below
scripts/run_model.sh eliana-asr-1.0-vi --suite vi-asr --mode offline
scripts/run_model.sh eliana-asr-1.0-vi --suite vi-asr --mode streaming-0.48
```

The lock files in `envs/` target Linux x86_64 (manylinux_2_28), Python 3.12 and CUDA 12.6. On other platforms, install the harness and the model's own package in a fresh environment instead (for Eliana: `pip install -e . eliana-asr==1.0.0`).

## Bộ test

Suite `vi-asr` gồm 14 tập, chia thành hai nhóm:

- **Nhóm A** (8 tập test công khai phổ biến): Bud500, Common Voice 17, FLEURS, GigaSpeech2, LSVSC, PhoAudiobook, ViMD, VIVOS.
- **Nhóm B** (ngoài miền và chuyên ngành): VietMed (y tế); bốn tập chuyên ngành (công nghệ, tài chính, giáo dục, hành chính công) gộp chung thành một đơn vị tính điểm; Speech-MASSIVE (câu lệnh cho trợ lý ảo).

Suite `vi-asr-dev` gồm các tập dev tương ứng, dùng trong quá trình phát triển model.

Mỗi kết quả được báo cáo theo hai cách tính điểm: `full` (mọi câu, chữ số trong văn bản được đổi thành chữ) và `digit_free` (chỉ gồm những câu mà nhãn tham chiếu không có chữ số).

## Cài đặt

```bash
pip install -e ".[data,dev]"
pytest
```

## Tải dữ liệu

Harness không phân phối lại audio hay nhãn tham chiếu. Script dưới đây tải từng tập từ nguồn gốc theo đúng revision đã cố định, chuyển audio về FLAC mono 16 kHz và tạo `manifest.jsonl`:

```bash
export VI_ASR_BENCH_DATA=/đường/dẫn/dữ-liệu      # mặc định: ./data
python scripts/download_test_sets.py --suite vi-asr
python scripts/download_test_sets.py --suite vi-asr --only fleurs vivos
```

Bốn tập yêu cầu cấp quyền truy cập (gated: Bud500, GigaSpeech2, PhoAudiobook, Speech-MASSIVE test): bấm chấp nhận điều khoản trên trang dataset, rồi đăng nhập bằng `hf auth login` với cùng tài khoản đó.

## Chấm lại kết quả đã công bố

Kết quả nhận dạng từng câu của mỗi model nằm ở `results/hyps/<model>/<chế độ>/<tập>.jsonl`, nên có thể chấm điểm lại mà không cần chạy lại model:

```bash
python eval.py --suite vi-asr --rescore-only                     # bảng tổng hợp mọi model (cần tải dữ liệu trước)
python eval.py --suite vi-asr --compare model-a model-b          # khoảng tin cậy bootstrap theo cặp
python check_win_rule.py --model <id>                            # kiểm tra năm điều kiện của luật thắng
```

PhoAudiobook cấm phân phối lại nội dung, nên với tập này harness chỉ công bố số lỗi của từng câu ở `results/errors/`; bảng xếp hạng vẫn tính lại được từ các file này.

## Chạy một model

Mỗi model có một adapter trong `vi_asr_bench/adapters/` và một môi trường Python riêng, cài từ file lock (có mã băm từng gói) trong `envs/`:

```bash
scripts/setup_adapter_env.sh phowhisper
scripts/run_model.sh phowhisper-large --suite vi-asr
python eval.py --model phowhisper-large --suite vi-asr --rescore-only
```

Nếu lượt chạy bị ngắt, chạy lại cùng lệnh để tiếp tục: các câu đã có kết quả sẽ được bỏ qua.

`scripts/setup_adapter_env.sh` cần [uv](https://docs.astral.sh/uv/). Các file lock trong `envs/` được khóa cho Linux x86_64 (manylinux_2_28), Python 3.12 và CUDA 12.6; trên nền tảng khác, cài harness và gói của model vào một môi trường riêng.

### Eliana-ASR-1.0-vi

```bash
scripts/setup_adapter_env.sh eliana
scripts/run_model.sh eliana-asr-1.0-vi --suite vi-asr --mode offline
scripts/run_model.sh eliana-asr-1.0-vi --suite vi-asr --mode streaming-0.48
```

Adapter `vi_asr_bench/adapters/eliana.py` dùng gói `eliana-asr==1.0.0` và revision Hugging Face đã ghim; đây là đường tái lập cho người ngoài. Kết quả của Eliana trong `results/` được chấm từ checkpoint xuất ra, mà `model.safetensors` đóng gói lại không mất mát (đã so từng tensor), cùng cách cắt câu dài 28 giây và cùng mặt nạ chunk 0,48 giây. Toàn bộ suite chưa được chạy lại qua adapter công khai.

Nhật ký chấm test của Eliana (luật, mục 11): các tập test được chấm đúng một lần.

| Ngày | Chế độ | Checkpoint | Lý do |
|---|---|---|---|
| 2026-12-02 | offline, streaming-0.48 | checkpoint xuất ra mà `model.safetensors` của bản phát hành đóng gói lại không mất mát | chấm bản phát hành, sau khi cấu hình và checkpoint đã được chọn trên suite dev |

## Thêm một model

1. Viết một lớp kế thừa `vi_asr_bench.adapters.base.Adapter` với đúng một phương thức:
   `transcribe_waveforms(waveforms, sample_rate=16000, streaming_chunk_s=None) -> list[str]`.
   Khai báo `param_count`, và `supports_streaming = True` nếu model có chế độ streaming chính thức.
2. Đăng ký model trong `vi_asr_bench/adapters/__init__.py`, thêm `envs/<tên>.in` và tạo file lock (lệnh nằm ở đầu `scripts/setup_adapter_env.sh`).
3. Với model có streaming, chạy bài kiểm tra streaming tiêu chuẩn trước khi chấm toàn bộ suite:
   `scripts/run_model.sh --probe <model-id> --chunk 0.48`.

Bộ chuẩn hóa, cách chấm, định nghĩa suite và văn bản luật đã được cố định bằng mã băm (`suites/FROZEN.sha256`, kiểm tra bằng `python scripts/compute_frozen_hash.py --check`). Khi thêm model, không được sửa các file này.

## Giấy phép

Mã nguồn của harness được phát hành theo [Apache License 2.0](LICENSE). Giấy phép này chỉ áp dụng cho mã nguồn; audio và nhãn của các tập test thuộc giấy phép của từng bộ dữ liệu gốc, và harness không phân phối lại chúng.
