"""Test bonus S4: Dr. GRPO, mỗi test có ví dụ tính tay trong comment."""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo import (
    check_finite_matrix,
    dr_grpo_advantages,
    dr_grpo_aggregate,
    token_weights,
)


# --- 1. Advantage không chia std -------------------------------------------

def test_advantage_hand_example():
    # rewards [1, 0, 0, 1], G=4: mean = 0.5 -> [0.5, -0.5, -0.5, 0.5].
    # GRPO gốc chia thêm std mẫu = sqrt(1/3) ≈ 0.57735 (+eps) -> ±0.865875.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.865875430, abs=1e-6)


def test_std_bias_hard_group():
    # Nhóm khó: 1 đúng / 8 mẫu. mean = 0.125.
    # Dr. GRPO: câu đúng có advantage 1 - 0.125 = 0.875.
    # GRPO: std mẫu = sqrt((0.875² + 7·0.125²) / 7) = sqrt(0.125) ≈ 0.353553,
    #       advantage ≈ 0.875 / (0.353553 + 1e-4) ≈ 2.4742 -> bị phóng to ~2,83 lần.
    rewards = [1, 0, 0, 0, 0, 0, 0, 0]
    dr = dr_grpo_advantages(rewards, 8)
    grpo, _ = group_advantages(rewards, 8)
    assert dr[0] == pytest.approx(0.875)
    assert dr[1] == pytest.approx(-0.125)
    assert grpo[0] == pytest.approx(0.875 / (math.sqrt(0.125) + 1e-4))
    assert grpo[0] / dr[0] > 2.8


def test_zero_std_group_still_zero():
    # Nhóm toàn đúng: mean = 1, mọi advantage = 0 (không có tín hiệu học).
    assert dr_grpo_advantages([1, 1, 1, 1], 4) == [0.0, 0.0, 0.0, 0.0]


# --- 2. Gộp loss chia hằng số N * L_max --------------------------------------

def test_aggregate_hand_example_vs_grpo_dapo():
    # per_token [[-1], [1, 1, 1]], toàn mask 1.
    # GRPO:    mean(-1, mean(1,1,1)) = mean(-1, 1) = 0.0
    # DAPO:    (-1 + 3) / 4 token     = 0.5
    # Dr.GRPO: (-1 + 3) / (2 · 4)     = 0.25
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert aggregate_loss(per_token, mask, "dapo") == 0.5
    assert dr_grpo_aggregate(per_token, mask, max_len=4) == 0.25


def test_end_to_end_length_bias():
    # Nhóm G=2: câu đúng ngắn (2 token, reward 1), câu sai dài (4 token, reward 0).
    # Advantage Dr. GRPO: [0.5, -0.5]. On-policy ratio = 1 nên token loss = -adv:
    #   câu đúng: [-0.5, -0.5], câu sai: [0.5, 0.5, 0.5, 0.5].
    # GRPO gộp:   mean(-0.5, 0.5) = 0.0 -> mỗi token câu sai chỉ nặng 1/8, câu đúng 1/4.
    # Dr.GRPO:    (-1.0 + 2.0) / (2 · 4) = 0.125 -> mọi token cùng nặng 1/8.
    adv = dr_grpo_advantages([1, 0], 2)
    lengths = [2, 4]
    per_token = [[clipped_token_loss(1.0, a) for _ in range(n)] for a, n in zip(adv, lengths)]
    mask = [[1] * n for n in lengths]
    assert per_token == [[-0.5, -0.5], [0.5, 0.5, 0.5, 0.5]]
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert dr_grpo_aggregate(per_token, mask, max_len=4) == 0.125


def test_mask_zero_tokens_ignored():
    # Token mask 0 bị bỏ: (2 + 4) / (2 · 3) = 1.0.
    assert dr_grpo_aggregate([[2.0, 99.0], [4.0, 99.0, 99.0]],
                             [[1, 0], [1, 0, 0]], max_len=3) == 1.0


def test_empty_and_invalid():
    assert dr_grpo_aggregate([], [], max_len=4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0, 2.0]], [[1, 1]], max_len=1)    # max_len quá nhỏ
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[True]], max_len=4)         # mask bool
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[float("nan")]], [[1]], max_len=4)


# --- 3. Trọng số token: thấy rõ thiên lệch độ dài ---------------------------

def test_token_weights_hand_example():
    # 2 completion dài 2 và 4, N = 2, L_max = 4, tổng 6 token.
    mask = [[1, 1], [1, 1, 1, 1]]
    assert token_weights(mask, "grpo") == [[0.25, 0.25], [0.125] * 4]       # 1/(2·2), 1/(2·4)
    assert token_weights(mask, "dapo") == [[1 / 6] * 2, [1 / 6] * 4]
    assert token_weights(mask, "dr_grpo", max_len=4) == [[0.125] * 2, [0.125] * 4]


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
def test_weights_reproduce_aggregate(loss_type):
    # loss gộp = Σ w_ij · l_ij cho cả ba cách gộp.
    per_token = [[0.5, 0.5, 0.0], [-0.2, -0.2, -0.2, -0.2]]
    mask = [[1, 1, 0], [1, 1, 1, 1]]
    w = token_weights(mask, loss_type, max_len=4)
    assert check_finite_matrix(w)
    weighted = math.fsum(wi * li for wr, lr in zip(w, per_token) for wi, li in zip(wr, lr))
    if loss_type == "dr_grpo":
        expected = dr_grpo_aggregate(per_token, mask, max_len=4)   # (1.0 - 0.8) / 8 = 0.025
        assert expected == pytest.approx(0.025)
    else:
        expected = aggregate_loss(per_token, mask, loss_type)
    assert weighted == pytest.approx(expected)


def test_token_weights_invalid():
    with pytest.raises(ValueError):
        token_weights([[1]], "other")
    with pytest.raises(ValueError):
        token_weights([[1]], "dr_grpo")          # thiếu max_len
    with pytest.raises(ValueError):
        token_weights([[2]], "grpo")
