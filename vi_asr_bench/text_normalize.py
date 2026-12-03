"""Bộ chuẩn hóa văn bản dùng chung cho tham chiếu và bản chép lời.

Các bước, theo thứ tự: NFC và chữ thường; đổi chữ số thành chữ; mọi ký tự không phải chữ
cái thành khoảng trắng; đưa vị trí dấu thanh của vần `oa`, `oe`, `uy` về một kiểu; gộp
các cách đọc số tương đương.

Đơn vị đếm lỗi là âm tiết: một dãy chữ cái liền nhau giữa hai khoảng trắng.
"""

from __future__ import annotations

import re
import unicodedata

from .number_words import canonicalize_number_words, convert_numbers

_TONE_MARKS = frozenset("̣̀́̃̉")  # huyền, sắc, ngã, hỏi, nặng
_VOWELS = frozenset("aăâeêioôơuưy")
# Âm tiết mở có vần oa, oe, uy: chính tả kiểu cũ đặt dấu trên chữ đầu (hòa, khỏe, thủy),
# kiểu mới đặt trên chữ sau (hoà, khoẻ, thuỷ). Dạng chuẩn ở đây là kiểu cũ.
# Chữ q bị loại khỏi phụ âm đầu: trong "quý", chữ u thuộc phụ âm đầu "qu".
_OPEN_GLIDE_RHYME = re.compile(r"([bcdđghklmnprstvx]*)(oa|oe|uy)")


def _split_tone(token: str) -> tuple[str, str, int] | None:
    """Tách (âm tiết không thanh, dấu thanh, vị trí chữ mang thanh); None khi không có đúng một thanh."""
    base: list[str] = []
    found: list[tuple[str, int]] = []
    for index, char in enumerate(token):
        decomposed = unicodedata.normalize("NFD", char)
        tones = [mark for mark in decomposed if mark in _TONE_MARKS]
        if tones:
            found.append((tones[0], index))
            decomposed = "".join(mark for mark in decomposed if mark not in _TONE_MARKS)
        base.append(unicodedata.normalize("NFC", decomposed))
    if len(found) != 1 or any(len(char) != 1 for char in base):
        return None
    return "".join(base), found[0][0], found[0][1]


def fix_tone_placement(token: str) -> str:
    """Đưa dấu thanh của vần `oa`, `oe`, `uy` và của âm tiết bắt đầu bằng `qu` về vị trí chuẩn."""
    split = _split_tone(token)
    if split is None:
        return token
    base, tone, index = split
    if base.startswith("qu") and len(base) > 2 and base[2] in _VOWELS:
        target = 2 if index == 1 else index          # "qúy" -> "quý", "qủa" -> "quả"
    else:
        match = _OPEN_GLIDE_RHYME.fullmatch(base)
        if match is None:
            return token
        target = len(match.group(1))                 # "hoà" -> "hòa", "thuỷ" -> "thủy"
    if target == index:
        return token
    chars = list(base)
    chars[target] = unicodedata.normalize("NFC", chars[target] + tone)
    return "".join(chars)


def _letters_only(text: str) -> str:
    """Giữ chữ cái và dấu phụ đi kèm; mọi ký tự khác thành khoảng trắng."""
    return "".join(ch if unicodedata.category(ch)[0] in "LM" else " " for ch in text)


def contains_digit(text: str) -> bool:
    """Câu có chứa chữ số hay không; dùng để chọn tập con `digit_free`."""
    return any(ch.isdecimal() for ch in text)


def normalize_tokens(text: str, canonical_numbers: bool = True) -> list[str]:
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).lower())
    text = convert_numbers(text).text
    # Dấu kết hợp đứng một mình (ví dụ dính sau một chữ số) không phải là một âm tiết.
    tokens = [fix_tone_placement(token) for token in _letters_only(text).split()
              if any(unicodedata.category(ch)[0] == "L" for ch in token)]
    return canonicalize_number_words(tokens) if canonical_numbers else tokens


def normalize(text: str, canonical_numbers: bool = True) -> str:
    """Chuẩn hóa một câu để chấm điểm.

    `canonical_numbers=False` giữ cách đọc số tự nhiên ("hai mươi lăm"), dùng khi dựng nhãn
    train; khi chấm điểm luôn để mặc định.
    """
    return " ".join(normalize_tokens(text, canonical_numbers))
