"""Bonus S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (chặt như C1, nhưng cho JSON):
- Completion bị cắt (truncated=True) -> 0.
- Dòng cuối không rỗng phải là MỘT object JSON, ví dụ {"net_quantity": -206}.
  Các dòng phía trên (lời giải) được bỏ qua.
- Object có đúng một khóa "net_quantity", không khóa thừa, không khóa trùng.
- Giá trị phải là số nguyên JSON thật: không bool (true/false), không float
  (12.0, 1e1), không chuỗi ("12"), không null, không NaN/Infinity, không -0.
- Đúng khi giá trị bằng int(answer); answer là chuỗi số nguyên chuẩn (C0).

Vì sao cần chặt: json.loads mặc định giữ khóa xuất hiện SAU CÙNG khi trùng
khóa, và trong Python bool là lớp con của int (True == 1). Một verifier
ngây thơ `json.loads(s)["net_quantity"] == int(answer)` sẽ bị khai thác bởi
'{"net_quantity": 5, "net_quantity": 12}' hoặc '{"net_quantity": true}'.

Chỉ dùng thư viện chuẩn. Chạy test: python -m pytest submission/stretch
"""

import json
import re

KEY = "net_quantity"
_C0 = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    """Lỗi nội bộ: JSON hợp lệ cú pháp nhưng vi phạm hợp đồng."""


def _no_duplicate_keys(pairs):
    # object_pairs_hook nhận đủ mọi cặp (khóa, giá trị), kể cả khóa trùng.
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("khóa trùng")
    return dict(pairs)


def _reject_constant(name):
    # Gọi cho NaN, Infinity, -Infinity (json mặc định chấp nhận chúng).
    raise _Reject(f"hằng số không hợp lệ: {name}")


def _parse_int(token: str) -> int:
    # Token số nguyên thô; JSON đã cấm số 0 đứng đầu, ta cấm thêm "-0".
    if token == "-0":
        raise _Reject("-0 không phải dạng chuẩn")
    return int(token)


def parse_net_quantity(text: str) -> int | None:
    """Trả giá trị net_quantity nếu dòng cuối đúng hợp đồng, ngược lại None."""
    if not isinstance(text, str):
        return None
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    if not (last.startswith("{") and last.endswith("}")):
        return None
    try:
        obj = json.loads(
            last,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
        )
    except (ValueError, RecursionError):  # gồm JSONDecodeError và _Reject
        return None
    if not isinstance(obj, dict) or set(obj) != {KEY}:
        return None
    value = obj[KEY]
    # type(...) is int loại bool (True là int trong Python) và float.
    if type(value) is not int:
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 nếu completion JSON đúng hợp đồng và đúng đáp án, ngược lại 0.0."""
    if truncated is not False:
        return 0.0
    if not isinstance(answer, str) or not _C0.fullmatch(answer):
        raise ValueError("answer phải là chuỗi số nguyên chuẩn (C0).")
    value = parse_net_quantity(text)
    return float(value is not None and value == int(answer))
