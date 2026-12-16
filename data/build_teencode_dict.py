"""Xây dựng từ điển chuẩn hóa teencode có kiểm chứng học thuật từ ViLexNorm (EACL 2024).

Nguồn chính:
    - Bài báo: Thanh-Nhi Nguyen, Thanh-Phong Le, Kiet Van Nguyen (2024).
      "ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text",
      EACL 2024, pp. 1421-1437 (https://aclanthology.org/2024.eacl-long.85).
    - Kho dữ liệu trích xuất NSW: https://github.com/AnhHoang0529/vn-nsw-dictionary
      (trích từ https://github.com/ngxtnhi/ViLexNorm).

Quy tắc lọc để an toàn cho từ điển tĩnh (tránh đổi nhầm từ tiếng Việt chuẩn):
    1. Chỉ lấy các mục ánh xạ đơn nghĩa (1-to-1), một từ thuần chữ cái (<= 12 ký tự;
       từ 1 ký tự chỉ giữ {'k', 'j', 'z', 'r'}).
    2. Loại bỏ các khóa trùng âm tiết tiếng Việt chuẩn trong pyvi (`words.txt`) hoặc
       vế phải của ViLexNorm, trừ danh sách trắng teencode rõ nghĩa (`WHITELIST`).
    3. Loại bỏ các từ tiếng Anh / đa nghĩa dễ gây nhiễu (`BLACKLIST`, vd. 'pro', 'ty', 'time').
    4. Bổ sung tập giải nhập nhằng miền đại học UIT-VSFC (`DOMAIN_OVERRIDES`, vd. 'gv', 'sv', 'đk').

Chạy:
    python data/build_teencode_dict.py
"""
import argparse
import inspect
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import pandas as pd
import pyvi

VILEXNORM_DICT_URL = (
    "https://raw.githubusercontent.com/AnhHoang0529/vn-nsw-dictionary/main/vi-nsw-dict.json"
)
VILEXNORM_REPO_URL = "https://github.com/ngxtnhi/ViLexNorm"
VN_NSW_REPO_URL = "https://github.com/AnhHoang0529/vn-nsw-dictionary"
VILEXNORM_PAPER_URL = "https://aclanthology.org/2024.eacl-long.85"

# Teencode rõ nghĩa ngay cả khi xuất hiện ít lần hoặc trùng âm tiết hiếm trong pyvi/VSFC
WHITELIST: Set[str] = {
    "ko", "k", "hok", "hem", "hổng", "hong", "đc", "dc", "vs", "j", "z", "zậy",
    "r", "lun", "mik", "nhìu", "qá", "wa", "bth", "bthg", "trc", "mn", "mng", "ng",
    "chx", "hỉu", "hiu", "zui", "tgian", "kthuc", "svien", "roài", "thík", "nhưg",
    "mìh", "ngừi", "bjo", "pp", "tg", "luônn", "chưaa", "hayy", "giỏiii",
}

# Từ tiếng Anh, viết tắt đa nghĩa hoặc từ không dấu dễ đụng từ tiếng Việt chuẩn
BLACKLIST: Set[str] = {
    "the", "time", "pro", "ty", "de", "co", "tam", "bi", "doc", "gs", "gt", "ht",
    "oi", "van", "vang", "lo", "so", "do", "qua", "thi", "thu", "tra", "lai",
    "nhung", "voi", "rat", "cham", "duoc", "luon", "dk", "òm",
}

# Giải nhập nhằng cho miền đánh giá giảng dạy UIT-VSFC & giữ tương thích ngược với DEFAULT_TEENCODE_DICT
DOMAIN_OVERRIDES: Dict[str, str] = {
    "gv": "giảng viên",
    "gvien": "giảng viên",
    "sv": "sinh viên",
    "svien": "sinh viên",
    "đk": "đăng ký",
    "dk": "đăng ký",
    "btap": "bài tập",
    "thik": "thích",
    "nhiu": "nhiều",
    "mk": "mình",
    "ntn": "như thế nào",
    "bt": "bình thường",
    "ok": "tốt",
    "oke": "tốt",
    "okey": "tốt",
    "okie": "tốt",
    "okay": "tốt",
    "khong": "không",
    "kg": "không",
    "kh": "không",
    "koff": "không",
    "k0": "không",
    "tks": "cảm ơn",
    "thanks": "cảm ơn",
    "bh": "bây giờ",
    "vkl": "rất",
    "vl": "rất",
    "vcl": "rất",
    "iu": "yêu",
}


def load_raw_vilexnorm(input_path: Optional[str] = None) -> Dict[str, object]:
    """Tải dữ liệu vi-nsw-dict.json từ file cục bộ hoặc GitHub."""
    if input_path:
        return json.loads(Path(input_path).read_text(encoding="utf-8"))
    req = urllib.request.Request(VILEXNORM_DICT_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_standard_syllables(raw_dict: Dict[str, object]) -> Set[str]:
    """Gom tập âm tiết tiếng Việt chuẩn từ pyvi (`words.txt`) và vế phải của ViLexNorm."""
    words_path = next(Path(inspect.getfile(pyvi)).parent.rglob("words.txt"))
    pyvi_sylls = set(
        re.findall(r"[^\W\d_]+", words_path.read_text(encoding="utf-8", errors="ignore").lower(), re.UNICODE)
    )
    rhs_sylls = {
        tok
        for vals in raw_dict.values()
        if isinstance(vals, list)
        for v in vals
        for tok in re.findall(r"[^\W\d_]+", str(v).lower(), re.UNICODE)
    }
    return pyvi_sylls | rhs_sylls


def filter_vilexnorm_entries(
    raw_dict: Dict[str, object], std_vn: Set[str]
) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Lọc ánh xạ 1-to-1 đơn từ an toàn từ ViLexNorm và hợp nhất DOMAIN_OVERRIDES."""
    filtered: Dict[str, str] = {}
    for k, v in raw_dict.items():
        if not (isinstance(v, list) and len(v) == 1):
            continue
        kl = str(k).strip().lower()
        vl = str(v[0]).strip().lower()
        if not kl or not vl or kl == vl or kl in BLACKLIST:
            continue
        if not re.fullmatch(r"[^\W\d_]+", kl, re.UNICODE):
            continue
        if len(kl) == 1 and kl not in {"k", "j", "z", "r"}:
            continue
        if len(kl) > 12:
            continue
        if not re.fullmatch(r"[^\W\d_]+( [^\W\d_]+)*", vl, re.UNICODE):
            continue
        if kl not in WHITELIST and kl in std_vn:
            continue
        filtered[kl] = vl

    merged = dict(filtered)
    merged.update(DOMAIN_OVERRIDES)
    sorted_dict = {k: merged[k] for k in sorted(merged)}
    counts = {
        "raw_entries": len(raw_dict),
        "filtered_vilexnorm_entries": len(filtered),
        "domain_overrides": len(DOMAIN_OVERRIDES),
        "final_entries": len(sorted_dict),
    }
    return sorted_dict, counts


def audit_on_vsfc(teencode_dict: Dict[str, str], audit_dir: Path) -> None:
    """Kiểm tra toàn bộ khóa khớp trên train/val/test UIT-VSFC để phát hiện đổi nhầm."""
    tok_counts: Counter = Counter()
    total_rows = 0
    for split in ("train", "val", "test"):
        p = audit_dir / f"{split}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        total_rows += len(df)
        for text in df["raw_text"].fillna("").astype(str):
            tok_counts.update(re.findall(r"[^\W\d_]+", text.lower(), re.UNICODE))
    if not total_rows:
        print(f"[Audit] Không tìm thấy CSV trong {audit_dir.as_posix()}, bỏ qua bước đối chiếu.")
        return

    hits = sorted(
        ((k, teencode_dict[k], tok_counts[k]) for k in teencode_dict if tok_counts[k] > 0),
        key=lambda x: -x[2],
    )
    print(f"[Audit] Đối chiếu trên {total_rows} câu UIT-VSFC: khớp {len(hits)} khóa.")
    for k, v, freq in hits:
        print(f"  {k:14s} -> {v:22s} (freq={freq})")


def main() -> None:
    p = argparse.ArgumentParser(description="Tạo data/teencode_dict.json từ ViLexNorm (EACL 2024).")
    p.add_argument("--input", default=None, help="Đường dẫn file vi-nsw-dict.json cục bộ (tùy chọn).")
    p.add_argument("--output", default="data/teencode_dict.json")
    p.add_argument("--meta-output", default="data/teencode_dict_meta.json")
    p.add_argument("--audit-dir", default="data/processed")
    args = p.parse_args()

    raw_dict = load_raw_vilexnorm(args.input)
    std_vn = load_standard_syllables(raw_dict)
    teencode_dict, counts = filter_vilexnorm_entries(raw_dict, std_vn)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(teencode_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "source": {
            "paper": "ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text",
            "authors": "Thanh-Nhi Nguyen, Thanh-Phong Le, Kiet Van Nguyen",
            "venue": "Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2024), pp. 1421-1437",
            "paper_url": VILEXNORM_PAPER_URL,
            "vilexnorm_repo": VILEXNORM_REPO_URL,
            "extracted_dict_repo": VN_NSW_REPO_URL,
            "extracted_dict_url": VILEXNORM_DICT_URL,
        },
        "filtering_rules": [
            "Keep unambiguous 1-to-1 single-word alphabetic keys (len <= 12; 1-char only in {'k','j','z','r'}) with pure alphabetic Vietnamese targets.",
            "Exclude keys colliding with standard Vietnamese syllables from pyvi words.txt or ViLexNorm normalized targets, except explicit WHITELIST teencode.",
            "Exclude noisy/ambiguous English or accentless tokens in BLACKLIST (e.g., 'pro', 'ty', 'time', 'the').",
            "Merge explicit UIT-VSFC university-domain disambiguations (DOMAIN_OVERRIDES).",
        ],
        "counts": counts,
        "whitelist": sorted(WHITELIST),
        "blacklist": sorted(BLACKLIST),
        "domain_overrides": DOMAIN_OVERRIDES,
    }
    meta_path = Path(args.meta_output)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Đã xuất {out_path.as_posix()} ({counts['final_entries']} mục: "
        f"{counts['filtered_vilexnorm_entries']} từ ViLexNorm + {counts['domain_overrides']} domain overrides; "
        f"lọc từ {counts['raw_entries']} mục gốc)."
    )
    print(f"Đã lưu metadata nguồn gốc: {meta_path.as_posix()}")
    audit_on_vsfc(teencode_dict, Path(args.audit_dir))


if __name__ == "__main__":
    main()
