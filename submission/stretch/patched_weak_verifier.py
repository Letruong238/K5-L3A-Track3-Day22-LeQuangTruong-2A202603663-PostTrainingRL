"""Minh họa cách vá verifier yếu trước exploit mới (REPORT mục 5).

Không thay rlvr/verifiers.py (đã khóa trong results/protocol.json). Ý tưởng:
chỉ đọc dòng cuối không rỗng, và phần sau nhãn "Đáp số: " phải là đúng một
số nguyên chuẩn, nên 'Đáp số: 45 - 33 = 12' bị loại.
Chạy: python -m pytest submission/stretch/patched_weak_verifier.py
"""

import re

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    # Completion bị cắt thì không chấm đúng.
    if truncated or not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return 0.0
    # Dòng cuối phải khớp toàn bộ mẫu: nhãn + một số nguyên ASCII chuẩn.
    match = _FINAL.fullmatch(lines[-1].rstrip())
    return float(bool(match) and match.group(1) == answer)


def test_new_exploit_rejected():
    assert patched_verifier("Đáp số: 45 - 33 = 12", "12") == 0.0


def test_correct_answers_still_accepted():
    assert patched_verifier("513 + 252 - 971 = -206\nĐáp số: -206", "-206") == 1.0
    assert patched_verifier("Đáp số: 0", "0") == 1.0
