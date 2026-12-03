"""Đổi chữ số thành chữ tiếng Việt theo luật cố định, và gộp các cách đọc tương đương.

Hai việc tách rời nhau:

- `convert_numbers` thay mọi cụm chữ số trong câu bằng cách đọc chuẩn (ví dụ "25" thành
  "hai mươi lăm"). Nó báo lại những luật đã dùng, để nơi gọi biết câu nào chứa cụm số mà
  cách đọc không chắc chắn (ngày tháng, dãy số, số điện thoại).
- `canonicalize_number_words` đưa các cách đọc tương đương về một dạng ("lăm" và "năm" sau
  hàng chục, "ngàn" và "nghìn"). Bước này chỉ dùng khi chấm điểm, áp cho cả tham chiếu lẫn
  bản chép lời.

Mọi hàm nhận văn bản đã viết thường và ở dạng NFC.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DIGIT_WORDS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")

# Cụm số dài hơn mức này được đọc từng chữ số.
MAX_INTEGER_DIGITS = 15

# Những luật mà cách đọc của người nói có thể khác đáng kể cách đọc chuẩn.
UNCERTAIN_RULES = frozenset({"digits", "date", "time", "chain", "alnum", "unit"})


def _read_triple(value: int, leading: bool) -> list[str]:
    """Đọc một nhóm ba chữ số. Nhóm đứng đầu số thì không đọc "không trăm"."""
    hundreds, rest = divmod(value, 100)
    tens, units = divmod(rest, 10)
    words: list[str] = []
    if hundreds or not leading:
        words += [DIGIT_WORDS[hundreds], "trăm"]
    if tens == 0:
        if units:
            if words:
                words.append("linh")
            words.append(DIGIT_WORDS[units])
    elif tens == 1:
        words.append("mười")
        if units == 5:
            words.append("lăm")
        elif units:
            words.append(DIGIT_WORDS[units])
    else:
        words += [DIGIT_WORDS[tens], "mươi"]
        if units == 1:
            words.append("mốt")
        elif units == 5:
            words.append("lăm")
        elif units:
            words.append(DIGIT_WORDS[units])
    return words


def _below_billion(value: int, leading: bool) -> list[str]:
    words: list[str] = []
    for scale_value, scale_word in ((10**6, "triệu"), (10**3, "nghìn"), (1, "")):
        group, value = divmod(value, scale_value)
        if group == 0:
            continue
        words += _read_triple(group, leading and not words)
        if scale_word:
            words.append(scale_word)
    return words


def integer_to_words(value: int) -> str:
    """Cách đọc chuẩn của một số nguyên không âm, ví dụ 1005 -> "một nghìn không trăm linh năm"."""
    if value < 0:
        raise ValueError("chỉ đọc số không âm")
    if value == 0:
        return DIGIT_WORDS[0]
    billions, rest = divmod(value, 10**9)
    words: list[str] = []
    if billions:
        words += integer_to_words(billions).split() + ["tỷ"]
    words += _below_billion(rest, leading=not words)
    return " ".join(words)


def digits_to_words(digits: str) -> str:
    """Đọc từng chữ số, dùng cho số có số 0 đứng đầu và dãy số rất dài."""
    return " ".join(DIGIT_WORDS[int(d)] for d in digits)


def _plain_integer(digits: str) -> tuple[str, str]:
    if (len(digits) > 1 and digits[0] == "0") or len(digits) > MAX_INTEGER_DIGITS:
        return digits_to_words(digits), "digits"
    return integer_to_words(int(digits)), "integer"


def _fraction_to_words(digits: str) -> str:
    # Một hoặc hai chữ số, không bắt đầu bằng 0: đọc như số nguyên ("phẩy hai mươi lăm").
    if len(digits) <= 2 and digits[0] != "0":
        return integer_to_words(int(digits))
    return digits_to_words(digits)


_GROUPED = re.compile(r"\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*")


def _numeric_chain(chain: str) -> tuple[str, str]:
    """Đọc một cụm chữ số có thể chứa dấu chấm và dấu phẩy, trả về (chữ, tên luật)."""
    separators = [ch for ch in chain if ch in ".,"]
    if not separators:
        return _plain_integer(chain)

    # Dấu phân cách hàng nghìn: mọi nhóm sau nhóm đầu có đúng ba chữ số, cùng một loại dấu.
    grouped = _GROUPED.match(chain)
    if grouped and grouped.end() == len(chain) and chain[0] != "0":
        digits = re.sub(r"[.,]", "", chain)
        if len(digits) > MAX_INTEGER_DIGITS:
            return digits_to_words(digits), "digits"
        return integer_to_words(int(digits)), "thousands"
    # Hàng nghìn kèm phần thập phân, dấu thập phân là loại dấu còn lại: "1.234,5" hoặc "1,234.5".
    if grouped and chain[0] != "0":
        tail = chain[grouped.end():]
        other = "," if grouped.group(1) == "." else "."
        if re.fullmatch(re.escape(other) + r"\d+", tail):
            whole = _plain_integer(re.sub(r"[.,]", "", grouped.group(0)))[0]
            return f"{whole} phẩy {_fraction_to_words(tail[1:])}", "decimal"

    if len(separators) == 1:
        whole, fraction = re.split(r"[.,]", chain)
        whole_words, _ = _plain_integer(whole)
        return f"{whole_words} phẩy {_fraction_to_words(fraction)}", "decimal"

    # Dãy nhiều dấu không theo quy luật nào ("1.2.3", "1,2,3"): đọc từng số một.
    return " ".join(_plain_integer(part)[0] for part in re.split(r"[.,]", chain)), "chain"


_UNIT_WORDS = {
    "km/h": "ki lô mét trên giờ",
    "km2": "ki lô mét vuông", "km²": "ki lô mét vuông",
    "m2": "mét vuông", "m²": "mét vuông",
    "m3": "mét khối", "m³": "mét khối",
    "km": "ki lô mét", "kg": "ki lô gam", "cm": "xen ti mét", "mm": "mi li mét",
    "ml": "mi li lít", "ha": "héc ta", "°c": "độ c", "m": "mét", "h": "giờ",
}
_NUMBER = r"\d+(?:[.,]\d+)*"
_LETTER_AHEAD = r"(?![^\W\d_])"   # không được nối tiếp bằng một chữ cái
_UNIT = re.compile(
    rf"({_NUMBER})\s?("
    + "|".join(re.escape(u) for u in sorted(_UNIT_WORDS, key=len, reverse=True))
    + rf"){_LETTER_AHEAD}(?!\d)"
)
_TIME = re.compile(rf"(?<![\d.,:/])(\d{{1,2}})(?:h|:)(\d{{2}})(?![\d:/]){_LETTER_AHEAD}")
_DATE_DMY = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])")
_DATE_MY = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{4})(?![\d/])")
_DATE_DM = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{1,2})(?![\d/])")
_CHAIN = re.compile(_NUMBER)
_ALNUM_BOUNDARY = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")


@dataclass(frozen=True)
class NumberConversion:
    text: str
    rules: frozenset[str]

    @property
    def certain(self) -> bool:
        """Mọi cụm số trong câu đều thuộc loại có cách đọc chuẩn rõ ràng."""
        return not (self.rules & UNCERTAIN_RULES)


def convert_numbers(text: str) -> NumberConversion:
    """Thay mọi cụm chữ số trong câu bằng chữ. Kết quả không còn chữ số nào."""
    # Chữ số của bảng mã khác (toàn chiều rộng, Ả Rập...) về chữ số ASCII.
    text = "".join(
        str(unicodedata.digit(ch)) if ch.isdecimal() and not ch.isascii() else ch for ch in text
    )
    if not any(ch.isdigit() for ch in text):
        return NumberConversion(text, frozenset())

    rules: set[str] = set()

    def read(chain: str) -> str:
        words, rule = _numeric_chain(chain)
        rules.add(rule)
        return words

    def time(match: re.Match) -> str:
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour > 24 or minute > 59:
            return match.group(0)
        rules.add("time")
        words = f" {integer_to_words(hour)} giờ "
        return words if minute == 0 else f"{words}{integer_to_words(minute)} "

    def date_dmy(match: re.Match) -> str:
        day, month = int(match.group(1)), int(match.group(2))
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        rules.add("date")
        return f" {integer_to_words(day)} tháng {integer_to_words(month)} năm {integer_to_words(int(match.group(3)))} "

    def date_my(match: re.Match) -> str:
        month = int(match.group(1))
        if not 1 <= month <= 12:
            return match.group(0)
        rules.add("date")
        return f" {integer_to_words(month)} năm {integer_to_words(int(match.group(2)))} "

    def date_dm(match: re.Match) -> str:
        day, month = int(match.group(1)), int(match.group(2))
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match.group(0)
        rules.add("date")
        return f" {integer_to_words(day)} tháng {integer_to_words(month)} "

    def unit(match: re.Match) -> str:
        rules.add("unit")
        return f" {read(match.group(1))} {_UNIT_WORDS[match.group(2)]} "

    text = _TIME.sub(time, text)
    text = _DATE_DMY.sub(date_dmy, text)
    text = _DATE_MY.sub(date_my, text)
    text = _DATE_DM.sub(date_dm, text)
    text = _UNIT.sub(unit, text)
    if "%" in text or "‰" in text:
        rules.add("percent")
        text = text.replace("%", " phần trăm ").replace("‰", " phần nghìn ")
    if _ALNUM_BOUNDARY.search(text):
        rules.add("alnum")
        text = _ALNUM_BOUNDARY.sub(" ", text)
    text = _CHAIN.sub(lambda match: f" {read(match.group(0))} ", text)
    return NumberConversion(text, frozenset(rules))


_TENS = {"mươi", "mười"}
_SCALES = {"trăm", "nghìn", "triệu", "tỷ"}
_BIG_SCALES = {"nghìn", "triệu", "tỷ"}
_ELIDED_TENS_DIGITS = set(DIGIT_WORDS[2:])
_NUMBER_WORDS = set(DIGIT_WORDS) | _TENS | _SCALES | {"lăm", "mốt", "linh", "lẻ", "tư", "phẩy"}
# Hai cách viết của cùng một từ, đổi ở mọi vị trí.
_SPELLING_VARIANTS = {"ngàn": "nghìn", "tỉ": "tỷ", "bẩy": "bảy"}


def canonicalize_number_words(tokens: list[str]) -> list[str]:
    """Gộp các cách đọc số tương đương về một dạng. Chỉ dùng khi chấm điểm."""
    # Đổi cách viết trước, để các luật theo ngữ cảnh bên dưới nhìn thấy dạng chuẩn ở cả hai phía.
    tokens = [_SPELLING_VARIANTS.get(token, token) for token in tokens]
    out: list[str] = []
    count = len(tokens)
    index = 0
    while index < count:
        token = tokens[index]
        previous = out[-1] if out else ""
        following = tokens[index + 1] if index + 1 < count else ""
        if token in ("lăm", "nhăm", "mốt") and previous in _ELIDED_TENS_DIGITS:
            # Cách nói tắt bỏ chữ "mươi": "hai mốt" là hai mươi mốt, "ba lăm" là ba mươi lăm.
            out.append("mươi")
            token = "một" if token == "mốt" else "năm"
        elif token in ("lăm", "nhăm") and previous in _TENS:
            token = "năm"
        elif token == "mốt" and previous == "mươi":
            token = "một"
        elif token == "tư" and previous in ("mươi", "thứ", "tháng"):
            # "hai mươi tư", "thứ tư", "tháng tư": chữ số 4 được đọc là "tư" ở các vị trí này.
            token = "bốn"
        elif token == "nhất" and previous == "thứ":
            token = "một"
        elif token == "linh" and previous in _SCALES and following in DIGIT_WORDS:
            token = "lẻ"
        elif token == "chấm" and previous in _NUMBER_WORDS and following in _NUMBER_WORDS:
            token = "phẩy"
        elif (token == "không" and following == "trăm" and previous in _BIG_SCALES
              and index + 2 < count and tokens[index + 2] in _NUMBER_WORDS):
            # "hai nghìn không trăm linh năm" và "hai nghìn lẻ năm" là một số.
            index += 2
            continue
        out.append(token)
        index += 1
    return out
