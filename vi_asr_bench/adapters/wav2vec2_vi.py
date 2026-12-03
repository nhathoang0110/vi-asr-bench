"""wav2vec2 CTC tiếng Việt của Nguyễn Thái Bình (nguyenvulebinh), giải mã greedy CTC không LM.

Cách gọi theo model card của hai repo: feature extractor của repo chuẩn hóa sóng âm, model cho
logits, lấy argmax rồi `tokenizer.decode` (gộp ký tự lặp và bỏ blank). Adapter đi đúng đường đó qua
pipeline `automatic-speech-recognition` của transformers, ở dạng CTC thuần.

- Không dùng LM. Repo base-250h kèm LM 4-gram, repo VLSP2020 kèm LM 5-gram; card báo WER cả khi có
  và không có LM. Bảng chính không dùng LM (luật mục 6), nên adapter dùng dòng "take argmax and
  decode" / "Output transcript without LM" của card, và từ chối chạy nếu pipeline nhận nhầm bộ giải mã LM.
- Từng câu một, float32, như ví dụ của card. Feature extractor của cả hai repo không trả attention
  mask, nên ghép lô có đệm số 0 sẽ đổi kết quả; vì vậy pipeline chạy với `batch_size=1`.
- Câu dài: card của bản base-250h (và README của vietai/ASR) ghi audio nên ngắn hơn 10 giây nhưng
  không hướng dẫn cách xử lý câu dài hơn. Adapter cắt câu dài hơn 10 giây bằng cách cắt chồng lấn của
  pipeline CTC trong transformers (`chunk_length_s=10`, mỗi bên chồng 1/6 đoạn, bỏ logits ở phần
  chồng rồi ghép); câu ngắn hơn 10 giây đi trọn một lượt như card. Card của bản VLSP2020 không nêu giới
  hạn độ dài, nên câu được đưa nguyên một lượt.
- Bản VLSP2020 có đầu ra riêng (ba lớp Linear + BatchNorm trước lớp CTC) nằm trong `model_handling.py`
  của repo; card nạp lớp model từ file đó. Adapter tải file ở đúng commit đã ghim và nạp lớp từ đó.

Model chỉ dành cho tiếng Việt và không có tham số ngôn ngữ.
"""

from __future__ import annotations

import numpy as np

from .base import SAMPLE_RATE, Adapter


class Wav2Vec2Ctc(Adapter):
    hf_repo: str
    revision: str
    #: Độ dài đoạn cắt câu dài (giây); None là đưa cả câu một lượt.
    chunk_length_s: float | None = None
    # Đếm lúc nạp: tổng tham số của model.
    param_count = None
    supports_streaming = False
    batch_seconds = 480.0

    def __init__(self) -> None:
        import os

        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        import torch
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, pipeline

        model = self.model_class().from_pretrained(self.hf_repo, revision=self.revision)
        options = {"chunk_length_s": self.chunk_length_s} if self.chunk_length_s else {}
        self._pipe = pipeline(
            "automatic-speech-recognition", model=model,
            tokenizer=Wav2Vec2CTCTokenizer.from_pretrained(self.hf_repo, revision=self.revision),
            feature_extractor=Wav2Vec2FeatureExtractor.from_pretrained(self.hf_repo, revision=self.revision),
            device=0 if torch.cuda.is_available() else -1, **options,
        )
        if self._pipe.type != "ctc":
            raise RuntimeError(f"{self.model_id}: pipeline chạy kiểu {self._pipe.type!r}, cần CTC thuần không LM")
        self.param_count = sum(p.numel() for p in model.parameters())

    def model_class(self):
        from transformers import Wav2Vec2ForCTC

        return Wav2Vec2ForCTC

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        inputs = [{"raw": waveform, "sampling_rate": sample_rate} for waveform in waveforms]
        outputs = self._pipe(inputs, batch_size=1)
        return [output["text"].strip() for output in outputs]


class Wav2Vec2BaseVietnamese250h(Wav2Vec2Ctc):
    model_id = "wav2vec2-base-vietnamese-250h"
    hf_repo = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
    revision = "69e9000591623e5a4fc2f502407860bcdc0de0b2"
    chunk_length_s = 10.0


class Wav2Vec2LargeViVlsp2020(Wav2Vec2Ctc):
    model_id = "wav2vec2-large-vi-vlsp2020"
    hf_repo = "nguyenvulebinh/wav2vec2-large-vi-vlsp2020"
    revision = "7e9c5f9a4ade3260907bb7ad12af99487bf855dc"
    model_code_file = "model_handling.py"

    def model_class(self):
        import importlib.util

        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.hf_repo, self.model_code_file, revision=self.revision)
        spec = importlib.util.spec_from_file_location("wav2vec2_vlsp2020_model_handling", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Wav2Vec2ForCTC
