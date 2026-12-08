"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    """True nếu value là int thật (loại bool)."""
    return type(value) is int


def _is_finite_number(value) -> bool:
    """True nếu value là int/float hữu hạn (loại bool)."""
    return type(value) in (int, float) and math.isfinite(value)


def _is_name(value) -> bool:
    """True nếu value là str khác rỗng."""
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for name, value in (("n", n), ("c", c), ("k", k)):
        if not _is_int(value):
            raise ValueError(f"{name} phải là int, nhận {value!r}")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0  # không thể rút đủ k mẫu sai -> chắc chắn có ít nhất một mẫu đúng
    # 1 - xác suất k mẫu rút không hoàn lại đều sai.
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for label, data in (("a", a), ("b", b), ("families", families)):
        if not isinstance(data, dict):
            raise ValueError(f"{label} phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_is_name(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_finite_number(a[i]) and _is_finite_number(b[i]) for i in ids):
        raise ValueError("a và b chỉ chứa số hữu hạn.")
    if not all(_is_name(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    # Gom delta theo họ; sắp họ rồi ID theo thứ tự từ điển để kết quả không phụ thuộc thứ tự dict.
    by_family = {}
    for task_id in sorted(ids):
        by_family.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    groups = [by_family[family] for family in sorted(by_family)]
    total = sum(len(group) for group in groups)
    point = math.fsum(d for group in groups for d in group) / total  # ước lượng điểm trên cặp gốc

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        sampled = []
        for group in groups:  # lấy mẫu lại có hoàn lại bên trong từng họ (phân tầng)
            m = len(group)
            sampled.extend(group[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(sampled) / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]  # phân vị nearest-rank, không nội suy
    hi = means[math.ceil(0.975 * iters) - 1]
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy int dương.")
    k_values = list(k_list)
    if not k_values or not all(_is_int(k) and k > 0 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list phải là dãy int dương không trùng.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    # Bước 1: kiểm tra schema từng dòng và gom theo cặp (checkpoint, id).
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id"):
            if not _is_name(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng.")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} phải là bool.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "rows": [], "indices": set()})
        if pair["family"] != row["family"]:
            raise ValueError(f"Cặp {row['checkpoint']}/{row['id']} có nhiều họ.")
        if row["sample_idx"] in pair["indices"]:
            raise ValueError(f"Trùng sample_idx trong cặp {row['checkpoint']}/{row['id']}.")
        pair["indices"].add(row["sample_idx"])
        pair["rows"].append(row)

    for (checkpoint, task_id), pair in pairs.items():
        sampled = [r for r in pair["rows"] if not r["greedy"]]
        greedy = [r for r in pair["rows"] if r["greedy"]]
        if not sampled or len(greedy) != 1:
            raise ValueError(f"Cặp {checkpoint}/{task_id} cần ít nhất một mẫu thường và đúng một greedy.")
        if max(k_values) > len(sampled):
            raise ValueError(f"k lớn hơn số mẫu thường của cặp {checkpoint}/{task_id}.")

    def stats(selected_pairs) -> dict:
        """Tính các chỉ số trên một tập cặp (cả checkpoint hoặc một họ)."""
        result = {}
        for k in k_values:
            # pass@k của từng id trên mẫu thường, rồi trung bình đều các id.
            result[f"pass_at_{k}"] = _mean(
                pass_at_k(len(s), sum(r["correct"] for r in s), k)
                for s in ([r for r in p["rows"] if not r["greedy"]] for p in selected_pairs))
        all_rows = [r for p in selected_pairs for r in p["rows"]]
        result["greedy_accuracy"] = _mean(r["correct"] for r in all_rows if r["greedy"])
        result["format_rate"] = _mean(float(r["formatted"]) for r in all_rows)
        result["truncation_rate"] = _mean(float(r["truncated"]) for r in all_rows)
        result["mean_length"] = _mean(r["length"] for r in all_rows)
        return result

    # Bước 2: tổng hợp theo checkpoint (theo tên), kèm by_family (theo tên họ).
    summary = {}
    for checkpoint in sorted({c for c, _ in pairs}):
        selected = [p for (c, _), p in sorted(pairs.items()) if c == checkpoint]
        entry = stats(selected)
        entry["by_family"] = {family: stats([p for p in selected if p["family"] == family])
                              for family in sorted({p["family"] for p in selected})}
        summary[checkpoint] = entry
    return summary
