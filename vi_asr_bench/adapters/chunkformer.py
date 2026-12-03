"""ChunkFormer-CTC-Large-Vie và ChunkFormer-RNNT-Large-Vie, chạy bằng gói `chunkformer` như hướng dẫn
trên model card.

Repo trên Hugging Face đã đổi tên từ `khanhld/chunkformer-large-vie` sang
`khanhld/chunkformer-ctc-large-vie`; tên cũ chuyển hướng về tên mới.

Hàm `batch_decode` của tác giả chỉ nhận đường dẫn file và tự trích đặc trưng từ file. Để đi đúng
đường đó, adapter ghi từng sóng âm ra WAV PCM 16 bit trong thư mục tạm. Audio của suite vốn là
FLAC 16 bit nên bước này không mất thông tin.

Model chỉ dành cho tiếng Việt và API không có tham số ngôn ngữ.

Bản RNNT dùng cùng hàm `batch_decode` với cùng tham số trên model card; gói tự chọn giải mã
transducer tham lam (`batch_greedy_search`) theo cấu hình đóng gói trong checkpoint.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .base import SAMPLE_RATE, Adapter


class ChunkFormerLargeVie(Adapter):
    model_id = "chunkformer-large-vie"
    hf_repo = "khanhld/chunkformer-ctc-large-vie"
    revision = "311fc03558a895dc2b32957f2fb4236c7fb1455b"
    checkpoint_files = ["config.yaml", "global_cmvn", "pytorch_model.bin", "vocab.txt"]
    # Đếm lúc nạp: tham số của phần chạy khi chép lời (encoder và đầu CTC). Checkpoint còn kèm
    # một bộ giải mã attention khoảng 32M tham số mà cách giải mã CTC của tác giả không dùng.
    # Model card ghi 110M, là cỡ của riêng encoder.
    param_count = None
    # Cách giải mã của model card nhìn sang phải 128 khung (hơn 10 giây); tác giả không công bố
    # chế độ streaming cho model tiếng Việt này.
    supports_streaming = False
    batch_seconds = 480.0
    # Tham số giải mã đúng như ví dụ `batch_decode` trên model card.
    chunk_size = 64
    left_context_size = 128
    right_context_size = 128
    total_batch_duration = 1800

    def __init__(self) -> None:
        import os

        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        import torch
        from chunkformer import ChunkFormerModel
        from huggingface_hub import snapshot_download

        # Tải trước ở đúng commit: `from_pretrained` của gói gặp lỗi tải chỉ cảnh báo rồi đi tiếp.
        path = snapshot_download(self.hf_repo, revision=self.revision, allow_patterns=self.checkpoint_files)
        model = ChunkFormerModel.from_pretrained(path)
        self._model = model.to("cuda:0" if torch.cuda.is_available() else "cpu")
        self.param_count = sum(p.numel() for module in self._decoding_modules() for p in module.parameters())

    def _decoding_modules(self):
        return self._model.get_encoder(), self._model.get_ctc()

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        if not waveforms:
            return []
        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="chunkformer-") as tmp:
            paths = []
            for index, waveform in enumerate(waveforms):
                path = Path(tmp) / f"{index:05d}.wav"
                # libsndfile không tự kẹp khi đổi sang số nguyên: mẫu vượt ±1 sẽ bị tràn.
                sf.write(path, np.clip(waveform, -1.0, 1.0), sample_rate, subtype="PCM_16")
                paths.append(str(path))
            texts = self._model.batch_decode(
                paths, chunk_size=self.chunk_size, left_context_size=self.left_context_size,
                right_context_size=self.right_context_size, total_batch_duration=self.total_batch_duration)
        return [text.strip() for text in texts]


class ChunkFormerRnntLargeVie(ChunkFormerLargeVie):
    model_id = "chunkformer-rnnt-large-vie"
    hf_repo = "khanhld/chunkformer-rnnt-large-vie"
    revision = "9863592e00d6c02634c4ce2db8a4f3414f1ba7d6"
    checkpoint_files = ["config.yaml", "global_cmvn", "pytorch_model.pt", "vocab.txt", "tokenizer/*"]
    # Đếm lúc nạp: encoder, bộ dự đoán và bộ nối của transducer, là những phần giải mã tham lam
    # dùng. Model card ghi 113M.
    param_count = None
    # Model card chỉ hướng dẫn giải mã với ngữ cảnh phải 128 khung như bản CTC và không nhắc tới
    # streaming; tác giả chỉ phát hành checkpoint streaming cho tiếng Anh.
    supports_streaming = False

    def _decoding_modules(self):
        model = self._model.model
        return [module for name, module in model.named_children() if name not in ("ctc", "decoder")]
