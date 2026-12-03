"""Ca mẫu cho bộ chuẩn hóa và luật đổi số thành chữ."""

import pytest

from vi_asr_bench.number_words import (
    canonicalize_number_words,
    convert_numbers,
    integer_to_words,
)
from vi_asr_bench.text_normalize import contains_digit, fix_tone_placement, normalize

# (đầu vào, kết quả mong đợi của normalize)
NORMALIZE_CASES = [
    # Chữ thường, dấu câu, khoảng trắng
    ("Xin chào, Việt Nam!", "xin chào việt nam"),
    ("  nhiều   khoảng\ttrắng\n", "nhiều khoảng trắng"),
    ("ĐÀ NẴNG – HÀ NỘI", "đà nẵng hà nội"),
    ("“Trích dẫn” (trong ngoặc)…", "trích dẫn trong ngoặc"),
    ("Ê-đê và Gia-rai", "ê đê và gia rai"),
    ("a_b", "a b"),
    ("", ""),
    ("?!...", ""),
    # NFC: chuỗi tổ hợp và chuỗi dựng sẵn cho cùng kết quả
    ("tiếng Việt", "tiếng việt"),
    ("tóan", "tóan"),
    ("hòa", "hòa"),
    # Vị trí dấu thanh của vần oa, oe, uy
    ("hoà bình", "hòa bình"),
    ("hoá học", "hóa học"),
    ("hoạ sĩ", "họa sĩ"),
    ("toà nhà", "tòa nhà"),
    ("xoã tóc", "xõa tóc"),
    ("sức khoẻ", "sức khỏe"),
    ("loè loẹt", "lòe loẹt"),
    ("thuỷ điện", "thủy điện"),
    ("uỷ ban", "ủy ban"),
    ("tuỳ ý", "tùy ý"),
    ("huỷ bỏ", "hủy bỏ"),
    ("luỹ kế", "lũy kế"),
    ("oà khóc", "òa khóc"),
    # Ngoại lệ qu: chữ u thuộc phụ âm đầu
    ("qúy khách", "quý khách"),
    ("qủa táo", "quả táo"),
    ("qùa tặng", "quà tặng"),
    # Những chữ không được đổi
    ("quý", "quý"),
    ("thủy", "thủy"),
    ("hòa", "hòa"),
    ("quả quyết", "quả quyết"),
    ("hoàn toàn", "hoàn toàn"),
    ("thuyền trưởng", "thuyền trưởng"),
    ("khuya khoắt", "khuya khoắt"),
    ("của mía mưa", "của mía mưa"),
    ("thuế quốc gia", "thuế quốc gia"),
    ("hello world", "hello world"),
    # Số nguyên
    ("có 5 người", "có năm người"),
    ("lớp 10", "lớp mười"),
    ("15 phút", "mười năm phút"),
    ("21 tuổi", "hai mươi một tuổi"),
    ("24 giờ", "hai mươi bốn giờ"),
    ("105 nhà", "một trăm lẻ năm nhà"),
    ("năm 2024", "năm hai nghìn hai mươi bốn"),
    ("1005 con", "một nghìn lẻ năm con"),
    # Dấu phân cách hàng nghìn và số thập phân
    ("1.500 đồng", "một nghìn năm trăm đồng"),
    ("1,500 đồng", "một nghìn năm trăm đồng"),
    ("12.500.000 đồng", "mười hai triệu năm trăm nghìn đồng"),
    ("3,5 triệu", "ba phẩy năm triệu"),
    ("3.5 triệu", "ba phẩy năm triệu"),
    ("0,25", "không phẩy hai mươi năm"),
    ("3,05", "ba phẩy không năm"),
    ("3,1415", "ba phẩy một bốn một năm"),
    ("3,141", "ba nghìn một trăm bốn mươi một"),
    ("1.234,5", "một nghìn hai trăm ba mươi bốn phẩy năm"),
    ("1,234.5", "một nghìn hai trăm ba mươi bốn phẩy năm"),
    ("1.2.3", "một hai ba"),
    # Phần trăm, đơn vị, giờ, ngày tháng
    ("tăng 5%", "tăng năm phần trăm"),
    ("giảm 3,5 %", "giảm ba phẩy năm phần trăm"),
    ("dài 25km", "dài hai mươi năm ki lô mét"),
    ("nặng 10 kg", "nặng mười ki lô gam"),
    ("rộng 50m2", "rộng năm mươi mét vuông"),
    ("tốc độ 60km/h", "tốc độ sáu mươi ki lô mét trên giờ"),
    ("sốt 38,5°C", "sốt ba mươi tám phẩy năm độ c"),
    ("lúc 8h30", "lúc tám giờ ba mươi"),
    ("lúc 8:30", "lúc tám giờ ba mươi"),
    ("lúc 8h", "lúc tám giờ"),
    ("ngày 20/11", "ngày hai mươi tháng mười một"),
    ("ngày 2/9/1945", "ngày hai tháng chín năm một nghìn chín trăm bốn mươi năm"),
    ("tháng 11/2024", "tháng mười một năm hai nghìn hai mươi bốn"),
    # Chữ và số dính nhau, số 0 đứng đầu
    ("mạng 5G", "mạng năm g"),
    ("đội U23", "đội u hai mươi ba"),
    ("covid-19", "covid mười chín"),
    ("số 0912", "số không chín một hai"),
    ("F0", "f không"),
    # Gộp cách đọc tương đương
    ("hai mươi lăm", "hai mươi năm"),
    ("mười lăm", "mười năm"),
    ("hai mươi nhăm", "hai mươi năm"),
    ("hai mươi mốt", "hai mươi một"),
    ("hai mươi tư", "hai mươi bốn"),
    ("một trăm linh năm", "một trăm lẻ năm"),
    ("ba ngàn", "ba nghìn"),
    ("hai tỉ đồng", "hai tỷ đồng"),
    ("bẩy giờ", "bảy giờ"),
    ("ba chấm năm", "ba phẩy năm"),
    ("hai nghìn không trăm linh năm", "hai nghìn lẻ năm"),
    ("hai nghìn không trăm hai mươi tư", "hai nghìn hai mươi bốn"),
    ("hai mốt tuổi", "hai mươi một tuổi"),
    ("thứ tư", "thứ bốn"),
    ("thứ 4", "thứ bốn"),
    ("tháng tư", "tháng bốn"),
    ("ngày 30/4", "ngày ba mươi tháng bốn"),
    ("ngày ba mươi tháng tư", "ngày ba mươi tháng bốn"),
    ("lần thứ nhất", "lần thứ một"),
    ("lần thứ 1", "lần thứ một"),
    ("hai nghìn không trăm bẩy mươi", "hai nghìn bảy mươi"),
    ("2070", "hai nghìn bảy mươi"),
    ("một trăm linh bẩy", "một trăm lẻ bảy"),
    ("107", "một trăm lẻ bảy"),
    ("hai ngàn không trăm linh năm", "hai nghìn lẻ năm"),
    ("ba tỉ không trăm linh hai", "ba tỷ lẻ hai"),
    ("5\u0301 người", "năm người"),
    ("ba lăm nghìn", "ba mươi năm nghìn"),
    ("hai nghìn hai mốt", "hai nghìn hai mươi một"),
    ("quy định 06/2021", "quy định sáu năm hai nghìn hai mươi một"),
    # Những chữ giống số nhưng không nằm trong ngữ cảnh số thì giữ nguyên
    ("tư nhân", "tư nhân"),
    ("đầu tư", "đầu tư"),
    ("linh hồn", "linh hồn"),
    ("lung linh", "lung linh"),
    ("dấu chấm", "dấu chấm"),
    ("mốt thời trang", "mốt thời trang"),
    ("một mốt mới", "một mốt mới"),
    ("ba tư", "ba tư"),
    ("lăm le", "lăm le"),
    ("không trăm", "không trăm"),
]


@pytest.mark.parametrize("text, expected", NORMALIZE_CASES)
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_enough_golden_cases():
    assert len(NORMALIZE_CASES) >= 60


@pytest.mark.parametrize("text", [case[0] for case in NORMALIZE_CASES])
def test_normalize_is_idempotent(text):
    once = normalize(text)
    assert normalize(once) == once


@pytest.mark.parametrize("digits, words", [
    ("25", "hai mươi lăm"),
    ("21", "hai mươi mốt"),
    ("105", "một trăm linh năm"),
    ("2024", "hai nghìn không trăm hai mươi bốn"),
])
def test_training_form_keeps_natural_reading(digits, words):
    assert normalize(digits, canonical_numbers=False) == words


@pytest.mark.parametrize("value, words", [
    (0, "không"), (1, "một"), (10, "mười"), (11, "mười một"), (14, "mười bốn"), (15, "mười lăm"),
    (20, "hai mươi"), (21, "hai mươi mốt"), (24, "hai mươi bốn"), (25, "hai mươi lăm"),
    (99, "chín mươi chín"), (100, "một trăm"), (101, "một trăm linh một"), (110, "một trăm mười"),
    (111, "một trăm mười một"), (115, "một trăm mười lăm"), (121, "một trăm hai mươi mốt"),
    (1000, "một nghìn"), (1001, "một nghìn không trăm linh một"), (1050, "một nghìn không trăm năm mươi"),
    (1100, "một nghìn một trăm"), (10000, "mười nghìn"), (15000, "mười lăm nghìn"),
    (100000, "một trăm nghìn"), (1000000, "một triệu"), (1020000, "một triệu không trăm hai mươi nghìn"),
    (1000000000, "một tỷ"), (1000000005, "một tỷ không trăm linh năm"),
    (2500000000000, "hai nghìn năm trăm tỷ"),
])
def test_integer_to_words(value, words):
    assert integer_to_words(value) == words


def test_integer_to_words_rejects_negative():
    with pytest.raises(ValueError):
        integer_to_words(-1)


@pytest.mark.parametrize("text, rules, certain", [
    ("không có số", set(), True),
    ("có 5 người", {"integer"}, True),
    ("1.500 đồng", {"thousands"}, True),
    ("3,5 triệu", {"decimal"}, True),
    ("tăng 5%", {"integer", "percent"}, True),
    ("ngày 20/11", {"date"}, False),
    ("lúc 8h30", {"time"}, False),
    ("số 0912", {"digits"}, False),
    ("mạng 5g", {"alnum", "integer"}, False),
    ("dài 25km", {"unit", "integer"}, False),
    ("1.2.3", {"chain"}, False),
])
def test_convert_numbers_reports_rules(text, rules, certain):
    result = convert_numbers(text)
    assert set(result.rules) == rules
    assert result.certain is certain
    assert not contains_digit(result.text)


@pytest.mark.parametrize("text", [
    "1/2 chiếc bánh", "tỉ số 2-1", "25:61", "99/99", "32/13", "+84 912", "x²", "１２３", "3..5", "5,,6", "1,23,456",
])
def test_no_digit_survives(text):
    assert not contains_digit(normalize(text))


def test_fullwidth_digits_are_read():
    assert normalize("１２３") == "một trăm hai mươi ba"


def test_contains_digit():
    assert contains_digit("năm 2024")
    assert not contains_digit("năm hai nghìn")


@pytest.mark.parametrize("token, expected", [
    ("hoà", "hòa"), ("thuỷ", "thủy"), ("khoẻ", "khỏe"), ("qúy", "quý"),
    ("quý", "quý"), ("hòa", "hòa"), ("hoàn", "hoàn"), ("hoa", "hoa"), ("nghĩa", "nghĩa"),
])
def test_fix_tone_placement(token, expected):
    assert fix_tone_placement(token) == expected


def test_canonicalize_only_touches_number_context():
    tokens = "anh tư mua mốt mới và lăm le".split()
    assert canonicalize_number_words(tokens) == tokens


def test_grouped_number_longer_than_limit_is_read_digit_by_digit():
    assert normalize("1.000.000.000.000.000") == normalize("1000000000000000")
    assert not contains_digit(normalize("1" + ".000" * 1500))


def test_random_number_phrases_are_idempotent():
    import random

    words = ["không", "một", "hai", "bốn", "năm", "bảy", "bẩy", "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu",
             "tỷ", "tỉ", "linh", "lẻ", "lăm", "nhăm", "mốt", "tư", "chấm", "phẩy", "thứ", "tháng", "nhất", "5", "21"]
    rng = random.Random(0)
    for _ in range(20000):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 7)))
        once = normalize(text)
        assert normalize(once) == once, text
