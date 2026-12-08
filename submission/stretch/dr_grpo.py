"""Bonus S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu et al. 2025).

Dr. GRPO sửa hai thiên lệch (bias) của GRPO gốc:

1. Thiên lệch độ dài (length bias) khi gộp loss.
   GRPO lấy trung bình token TRONG từng completion rồi trung bình các completion,
   nên mỗi token của completion i có trọng số 1 / (N * |o_i|). Completion dài
   thì mỗi token bị "phạt" nhẹ hơn: với advantage âm, câu SAI mà DÀI ít bị phạt
   hơn câu sai ngắn -> mô hình có động cơ viết dài khi sai.
   Dr. GRPO chia tổng loss cho hằng số N * L_max, nên mọi token có cùng trọng số
   1 / (N * L_max), không phụ thuộc độ dài completion.

2. Thiên lệch độ khó (std bias) khi tính advantage.
   GRPO chia cho std của nhóm; nhóm gần như toàn đúng hoặc toàn sai có std nhỏ
   nên advantage bị phóng to. Dr. GRPO chỉ trừ trung bình nhóm (scale="none").

Tái dùng code đã kiểm thử trong rlvr/objectives.py, không sửa tệp đó.
Chỉ dùng thư viện chuẩn. Chạy test: python -m pytest submission/stretch
"""

import math

from rlvr.objectives import _is_finite_number, aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage của Dr. GRPO: r_i - mean(nhóm), không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def _kept_rows(per_token, mask):
    # Kiểm tra dữ liệu giống aggregate_loss bằng cách gọi nó (ném ValueError nếu sai).
    aggregate_loss(per_token, mask, "dapo")
    return [[x for x, m in zip(losses, flags) if m == 1]
            for losses, flags in zip(per_token, mask)]


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]],
                      max_len: int) -> float:
    """Loss Dr. GRPO = tổng token loss được giữ / (số completion * max_len).

    max_len là int dương và không nhỏ hơn độ dài hàng dài nhất. Hai list rỗng trả 0.0.
    Ví dụ [[-1], [1, 1, 1]], toàn mask 1, max_len=4: (-1 + 3) / (2 * 4) = 0.25.
    """
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    rows = _kept_rows(per_token, mask)
    if not rows:
        return 0.0
    if max(len(r) for r in per_token) > max_len:
        raise ValueError("max_len nhỏ hơn độ dài completion.")
    return math.fsum(x for row in rows for x in row) / (len(rows) * max_len)


def token_weights(mask: list[list[int]], loss_type: str,
                  max_len: int | None = None) -> list[list[float]]:
    """Trọng số mỗi token trong loss gộp (đạo hàm của loss gộp theo token loss).

    loss = sum_ij w_ij * l_ij. Dùng để thấy thiên lệch độ dài:
    grpo: 1 / (N * |o_i|)   dapo: 1 / tổng token giữ   dr_grpo: 1 / (N * max_len).
    Token có mask 0 có trọng số 0.
    """
    if not isinstance(mask, list) or not all(
            isinstance(row, list) and all(type(m) is int and m in (0, 1) for m in row)
            for row in mask):
        raise ValueError("mask chỉ nhận list các list int 0 hoặc 1.")
    n = len(mask)
    if n == 0:
        return []
    total = sum(sum(row) for row in mask)
    weights = []
    for row in mask:
        kept = sum(row)
        if loss_type == "grpo":
            w = 1.0 / (n * kept) if kept else 0.0
        elif loss_type == "dapo":
            w = 1.0 / total if total else 0.0
        elif loss_type == "dr_grpo":
            if type(max_len) is not int or max_len <= 0:
                raise ValueError("dr_grpo cần max_len là int dương.")
            w = 1.0 / (n * max_len)
        else:
            raise ValueError(f"loss_type không hợp lệ: {loss_type!r}")
        weights.append([w if m == 1 else 0.0 for m in row])
    return weights


def check_finite_matrix(values) -> bool:
    """True nếu values là list các list số hữu hạn (tiện cho test)."""
    return isinstance(values, list) and all(
        isinstance(row, list) and all(_is_finite_number(x) for x in row) for row in values)
