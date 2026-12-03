"""VieGem-ASR (5CD-AI), CTC trên encoder âm thanh EmbeddingGemma 2, chạy bằng mã `asr/` của tác giả.

Nguồn cách gọi: model card huggingface.co/5CD-AI/VieGem-ASR (đọc ngày 2026-12-02), mục "Usage".
Adapter làm đúng các bước của card: nạp `viegem_asr.pt`, dựng `CTCModel` và `Units` từ mã `asr/`
trong cùng repo, `load_state_dict(strict=False)`, chạy dưới `torch.autocast` bfloat16, giải mã
`greedy_decode` rồi `Units.decode`. Không dùng LM (`lm/`): chế độ offline của bảng là greedy, đúng
mặc định của card. Mã `asr/` được tải từ repo ở đúng commit ghim, không chép vào repo này.

- Offline: `model(..., streaming=False)` trên cả câu.
- Streaming: `model(..., streaming=True)`, chế độ streaming duy nhất của tác giả: chunk 12 khung
  (0,48 giây ở 25 khung/giây), attention của phần reader chỉ nhìn chunk hiện tại và các chunk trước.
  Logit của một chunk chỉ phụ thuộc audio tới hết chunk đó, nên chạy cả câu với mặt nạ chunk cho
  cùng kết quả như nhận audio từng chunk; `probe_streaming` kiểm lại điều này từ bên ngoài.

Card ghi "16 kHz mono, ≤ 30 s" trong ví dụ nhưng không hướng dẫn cách xử lý audio dài hơn, và mô
hình không có giới hạn độ dài cứng (không có mã hóa vị trí tuyệt đối). Adapter đưa nguyên câu vào
model ở cả hai chế độ; vài câu của suite dài hơn 30 giây.

Encoder gốc `google/embeddinggemma-2` được mã của tác giả nạp theo tên repo, không có revision.
Adapter tải nó ở commit ghim dưới đây rồi đưa đường dẫn cục bộ vào cấu hình, để model chạy đúng
encoder đã kiểm.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

from .base import SAMPLE_RATE, Adapter

FRAMES_PER_SECOND = 25


class VieGemAsr(Adapter):
    model_id = "viegem-asr"
    hf_repo = "5CD-AI/VieGem-ASR"
    revision = "95eae70b21fb0ef640e3ac4ea8cfa2380872ed20"
    code_files = ["asr/*.py", "viegem_asr.pt"]
    base_repo = "google/embeddinggemma-2"
    base_revision = "f9972ac22e696a105c482202646979e33e4b5a1e"
    base_files = ["*.json", "*.jinja", "model.safetensors"]
    # Đếm lúc nạp: encoder âm thanh của EmbeddingGemma 2 cộng phần reader và đầu CTC. Card ghi 359M.
    param_count = None
    supports_streaming = True
    #: Chế độ streaming của tác giả chỉ có một cỡ chunk, theo model card.
    author_chunk_s = 0.48
    batch_seconds = 480.0

    def __init__(self) -> None:
        # Xem ghi chú ở adapter Qwen3-ASR: tránh nhân Triton phải biên dịch lúc chạy.
        os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        code_dir = snapshot_download(self.hf_repo, revision=self.revision, allow_patterns=self.code_files)
        base_dir = snapshot_download(self.base_repo, revision=self.base_revision, allow_patterns=self.base_files)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        from asr.model import CTCModel, ModelConfig, greedy_decode
        from asr.text import Units

        checkpoint = torch.load(Path(code_dir) / "viegem_asr.pt", map_location="cpu")
        config = ModelConfig.from_dict(checkpoint["model_config"])
        if config.encoder_id != self.base_repo:
            raise RuntimeError(f"{self.model_id}: checkpoint cần encoder {config.encoder_id}, adapter ghim {self.base_repo}")
        if not math.isclose(config.chunk_frames / FRAMES_PER_SECOND, self.author_chunk_s):
            raise RuntimeError(f"{self.model_id}: chunk của checkpoint là {config.chunk_frames} khung, "
                               f"không phải {self.author_chunk_s} giây")
        config.encoder_id = base_dir
        self._units = Units(checkpoint["gemma_ids"])
        self._tokenizer = AutoTokenizer.from_pretrained(base_dir)
        model = CTCModel(config, self._units.gemma_ids)
        model.load_state_dict(checkpoint["model"], strict=False)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.to(self._device).eval()
        self._greedy_decode = greedy_decode
        self.param_count = sum(p.numel() for p in model.parameters())

    def transcribe_waveforms(self, waveforms: list[np.ndarray], sample_rate: int = SAMPLE_RATE,
                             streaming_chunk_s: float | None = None) -> list[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        streaming = streaming_chunk_s is not None
        if streaming and not math.isclose(streaming_chunk_s, self.author_chunk_s):
            raise ValueError(f"{self.model_id}: chế độ streaming của tác giả chỉ có chunk "
                             f"{self.author_chunk_s} giây, nhận {streaming_chunk_s}")
        if not waveforms:
            return []
        import torch

        lengths = [len(waveform) for waveform in waveforms]
        batch = np.zeros((len(waveforms), max(lengths)), dtype=np.float32)
        for row, waveform in enumerate(waveforms):
            batch[row, :len(waveform)] = waveform
        audio = torch.from_numpy(batch).to(self._device)
        audio_lengths = torch.tensor(lengths, device=self._device)
        with torch.no_grad(), torch.autocast(self._device.type, dtype=torch.bfloat16):
            logits, logit_lengths = self._model(audio, audio_lengths, streaming=streaming)
        units = self._greedy_decode(logits, logit_lengths)
        return [self._units.decode(self._tokenizer, sequence).strip() for sequence in units]
