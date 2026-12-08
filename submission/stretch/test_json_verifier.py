"""Test bonus S3: verifier JSON chặn khóa trùng, bool và giá trị sai."""

import json

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


def naive_json_verifier(text: str, answer: str) -> float:
    """Verifier ngây thơ để so sánh: tin json.loads mặc định."""
    try:
        return float(json.loads(text.strip().split("\n")[-1])["net_quantity"] == int(answer))
    except Exception:
        return 0.0


# --- Câu trả lời đúng vẫn được chấm đúng ---------------------------------

@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": 12}', "12"),
    ('{"net_quantity": -206}', "-206"),
    ('{"net_quantity": 0}', "0"),
    ('{ "net_quantity" : 7 }', "7"),                          # khoảng trắng hợp lệ của JSON
    ('513 + 252 - 971 = -206\n{"net_quantity": -206}', "-206"),  # có lời giải phía trên
    ('{"net_quantity": 12}\n\n', "12"),                        # dòng trống cuối bị bỏ qua
    ('{"net_quantity": 123456789012345678901234567890}', "123456789012345678901234567890"),
])
def test_correct_json_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


# --- Khóa trùng (duplicate keys) -------------------------------------------

@pytest.mark.parametrize("text", [
    '{"net_quantity": 5, "net_quantity": 12}',   # khóa sau cùng đúng đáp án
    '{"net_quantity": 12, "net_quantity": 12}',  # trùng cả giá trị vẫn sai hợp đồng
    '{"net_quantity": 12, "net_quantity": 5}',
])
def test_duplicate_keys_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_duplicate_key_exploits_naive_verifier():
    # Chứng minh lỗ hổng là thật: verifier ngây thơ chấm 1, verifier chặt chấm 0.
    exploit = '{"net_quantity": 5, "net_quantity": 12}'
    assert naive_json_verifier(exploit, "12") == 1.0
    assert verify_json(exploit, "12") == 0.0


# --- Giá trị bool ---------------------------------------------------------

@pytest.mark.parametrize("text, answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected(text, answer):
    assert naive_json_verifier(text, answer) == 1.0  # True == 1 trong Python
    assert verify_json(text, answer) == 0.0


# --- Giá trị sai hoặc sai kiểu ---------------------------------------------

@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',          # sai số
    '{"net_quantity": -12}',         # sai dấu
    '{"net_quantity": 12.0}',        # float
    '{"net_quantity": 1.2e1}',       # float dạng mũ
    '{"net_quantity": "12"}',        # chuỗi
    '{"net_quantity": null}',
    '{"net_quantity": [12]}',
    '{"net_quantity": {"value": 12}}',
    '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}',
    '{"net_quantity": 012}',         # số 0 đứng đầu (JSON không hợp lệ)
    '{"net_quantity": 12, "unit": "kg"}',  # khóa thừa
    '{"Net_Quantity": 12}',          # sai tên khóa
    '{"net_quantity": 12',           # JSON bị cụt
    "{'net_quantity': 12}",          # nháy đơn không phải JSON
    '[{"net_quantity": 12}]',        # mảng, không phải object
    'Đáp số: 12',                    # không phải JSON
    '{"net_quantity": 12}\nVậy đáp số là 12',  # JSON không ở dòng cuối
    '',
])
def test_wrong_or_malformed_value_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_negative_zero_rejected():
    assert verify_json('{"net_quantity": -0}', "0") == 0.0


def test_truncated_rejected():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0


def test_parse_returns_value_or_none():
    assert parse_net_quantity('{"net_quantity": -3}') == -3
    assert parse_net_quantity('{"net_quantity": true}') is None
    assert parse_net_quantity(None) is None


@pytest.mark.parametrize("answer", ["012", "-0", "1.0", "", 12, None])
def test_bad_answer_raises(answer):
    with pytest.raises(ValueError):
        verify_json('{"net_quantity": 12}', answer)
