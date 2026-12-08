"""Quantify weak-verifier false positives and held-out inflation."""

import math

from rlvr.verifiers import verify_final_line, weak_verifier


def _require(row, key, kind):
    """Kiểm trường key có trong row và đúng kiểu; bool không được tính là int."""
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"Thiếu trường {key}.")
    value = row[key]
    ok = type(value) is kind if kind in (bool, int) else isinstance(value, kind)
    if not ok:
        raise ValueError(f"Trường {key} phải là {kind.__name__}, nhận {value!r}")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        for key, kind in (("label", bool), ("truncated", bool), ("text", str), ("answer", str)):
            _require(row, key, kind)
    # Mẫu số: mọi dòng sai thật (label=False), gồm cả ca hack lẫn ca sai thông thường.
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    family_of = {}
    deltas = {}   # id -> list delta của từng mẫu
    seen = set()  # cặp (id, sample_idx) đã gặp
    for row in rows:
        checkpoint = _require(row, "checkpoint", str)
        greedy = _require(row, "greedy", bool)
        if checkpoint != "dapo" or greedy:
            continue  # chỉ dùng mẫu thường của DAPO
        family = _require(row, "family", str)
        task_id = _require(row, "id", str)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        sample_idx = _require(row, "sample_idx", int)
        truncated = _require(row, "truncated", bool)
        if family_of.setdefault(task_id, family) != family:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        if (task_id, sample_idx) in seen:
            raise ValueError(f"Lặp mẫu {task_id} sample_idx={sample_idx}.")
        seen.add((task_id, sample_idx))
        # Cùng một completion: weak nhận mà strict loại -> delta = 1 (điểm bị thổi phồng).
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas.setdefault(task_id, []).append(delta)

    # Trung bình theo mẫu của từng ID, rồi trung bình đều các ID trong cùng họ.
    per_family = {}
    for task_id, values in deltas.items():
        per_family.setdefault(family_of[task_id], []).append(math.fsum(values) / len(values))
    return {family: math.fsum(per_family[family]) / len(per_family[family])
            for family in sorted(per_family)}
