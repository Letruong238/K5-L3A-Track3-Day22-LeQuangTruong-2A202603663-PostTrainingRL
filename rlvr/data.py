"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
# Thứ tự ưu tiên khi trùng id: heldout trước, rồi dev, rồi train_pool.
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    """True nếu value là int thật (loại bool, vì bool là lớp con của int)."""
    return type(value) is int


def _tokenize(expr: str) -> list[tuple[str, str]]:
    """Tách biểu thức thành token: ("num", "-12"), ("op", "+"), ("(", "("), (")", ")")."""
    tokens = []
    i, n = 0, len(expr)
    # expect_operand = True nghĩa là vị trí này cần một toán hạng (số hoặc "(").
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch in " \t\n\r\f\v":
            i += 1
            continue
        if "0" <= ch <= "9" or (ch == "-" and expect_operand):
            start = i
            if ch == "-":
                # Dấu âm một ngôi phải đứng liền trước một chữ số.
                i += 1
                if i >= n or not ("0" <= expr[i] <= "9"):
                    raise ValueError(f"Dấu âm phải đứng liền trước số nguyên: {expr!r}")
            while i < n and "0" <= expr[i] <= "9":
                i += 1
            tokens.append(("num", expr[start:i]))
            expect_operand = False
            continue
        if ch in "+-*":
            tokens.append(("op", ch))
            expect_operand = True
        elif ch == "(":
            tokens.append(("(", ch))
            expect_operand = True
        elif ch == ")":
            tokens.append((")", ch))
            expect_operand = False
        else:
            raise ValueError(f"Ký tự không hợp lệ {ch!r} trong {expr!r}")
        i += 1
    return tokens


class _Parser:
    """Parser đệ quy: expr := term (('+'|'-') term)* ; term := atom ('*' atom)* ."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def take(self):
        token = self.peek()
        self.pos += 1
        return token

    def expr(self):
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            node = (op, node, self.term())  # kết hợp trái
        return node

    def term(self):
        node = self.atom()
        while self.peek() == ("op", "*"):
            self.take()
            node = ("*", node, self.atom())
        return node

    def atom(self):
        kind, text = self.take()
        if kind == "num":
            return int(text)
        if kind == "(":
            node = self.expr()
            if self.take()[0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            return node
        raise ValueError("Biểu thức sai cú pháp.")


def _canonical(node) -> str:
    """Chuẩn hóa cây: lá -> str(int); nút -> "(trái op phải)", sắp toán hạng với + và *."""
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    a, b = _canonical(left), _canonical(right)
    if op in "+*" and b < a:
        a, b = b, a
    return "(" + a + op + b + ")"


def _check_G(G) -> None:
    if not _is_int(G) or G < 1:
        raise ValueError(f"G phải là int ít nhất 1, nhận {G!r}")


def _validate_passrates(passrates) -> dict:
    """Kiểm tra các dòng pass rate, trả dict id -> c. Sai hoặc trùng id -> ValueError."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng pass rate phải là dict.")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"id không hợp lệ: {task_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family không hợp lệ ở {task_id}")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int từ 0 đến 8 ở {task_id}")
        if "n" in row and not (_is_int(row["n"]) and row["n"] == 8):
            raise ValueError(f"Trường n phải bằng 8 ở {task_id}")
        if task_id in by_id:
            raise ValueError(f"ID trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    parser = _Parser(_tokenize(expr))
    tree = parser.expr()
    if parser.pos != len(parser.tokens):
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")
    return _canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if isinstance(heldout_families, str):
        raise ValueError("heldout_families phải là tuple tên họ, không phải một chuỗi.")
    heldout = set(heldout_families)
    if not all(isinstance(name, str) for name in heldout):
        raise ValueError("Tên họ held-out phải là str.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    # Bước 1: kiểm tra từng dòng và xác định split đích.
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id, family, expr = row.get("id"), row.get("family"), row.get("expr")
        prompt, split = row.get("prompt"), row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"id không hợp lệ: {task_id!r}")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family không hợp lệ ở {task_id}")
        if not isinstance(expr, str):
            raise ValueError(f"expr phải là str ở {task_id}")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"prompt phải là danh sách message ở {task_id}")
        if split not in _SPLITS:
            raise ValueError(f"split không hợp lệ ở {task_id}: {split!r}")
        if family in heldout:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError(f"Họ {family} không thuộc held-out nhưng có split {split!r}")
        fingerprint = expr_fingerprint(expr)  # sai cú pháp -> ValueError
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((task_id, _SPLIT_PRIORITY[target], canonical_json, target, fingerprint, row))

    # Bước 2: duyệt theo id tăng dần, cùng id thì heldout > dev > train_pool, rồi theo JSON chuẩn.
    prepared.sort(key=lambda item: item[:3])

    # Bước 3: bỏ bài trùng id, prompt hoặc fingerprint với bài đã giữ.
    result = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for task_id, _, _, target, fingerprint, row in prepared:
        digest = prompt_hash(row["prompt"])
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        result[target].append(dict(row))  # bản sao nông, không sửa rows gốc
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"p phải là số hữu hạn trong [0, 1], nhận {p!r}")
    _check_G(G)
    if p in (0, 1) or G == 1:
        return 1.0
    # Xác suất cả G mẫu đúng + xác suất cả G mẫu sai.
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    for name, value in (("n", n), ("lo", lo), ("hi", hi)):
        if not _is_int(value):
            raise ValueError(f"{name} phải là int, nhận {value!r}")
    if n < 0:
        raise ValueError("n phải không âm.")
    if not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    # Giữ bài "vừa sức" (lo <= c <= hi), ưu tiên c gần 4 nhất (p gần 0.5).
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    # Luân phiên (round-robin) các họ theo tên tăng dần, mỗi vòng lấy một ID đầu mỗi họ.
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    positions = dict.fromkeys(queues, 0)
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    _check_G(G)
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("Mỗi ID phải là str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID trong passrates: {missing[:5]}")
    if not ids:
        return 0.0
    # Mỗi ID có trọng số như nhau: lấy trung bình xác suất zero-std với p = c / 8.
    probs = [zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids]
    return math.fsum(probs) / len(probs)
