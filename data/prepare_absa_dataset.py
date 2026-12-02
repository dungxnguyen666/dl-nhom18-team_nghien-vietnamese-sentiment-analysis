"""Tạo data/processed_absa/{train,val,test}.csv cho ABSA từ UIT-ViSFD gốc (TV3).

    python data/prepare_absa_dataset.py --train data/raw/Train.csv --val data/raw/Dev.csv \
        --test data/raw/Test.csv --comment-col comment --label-col label

Đầu ra: raw_text, clean_word_keep_punct và một cột 0..3 cho mỗi khía cạnh
(0 None, 1 Negative, 2 Neutral, 3 Positive).

GIẢ ĐỊNH CẦN KIỂM TRA: tên cột và dạng nhãn '{CAMERA#Positive};{SER&ACC#Negative}' của file ViSFD gốc.
Hãy chạy với --peek để in vài dòng đầu và kiểm tra trước khi xuất.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

# Đảm bảo import được `src` khi chạy trực tiếp: python data/prepare_absa_dataset.py
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.preprocessing.cleaner import clean_word_keep_punct
from src.utils.sentiment_utils import parse_visfd_label

ASPECTS_DEFAULT = ["SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE", "STORAGE", "DESIGN",
                 "PRICE", "GENERAL", "SER&ACC"]


def build(df, comment_col, label_col, aspects):
    parsed = df[label_col].map(lambda s: parse_visfd_label(s, aspects))
    out = pd.DataFrame(parsed.tolist(), columns=aspects)
    out.insert(0, "clean_word_keep_punct", df[comment_col].map(clean_word_keep_punct))
    out.insert(0, "raw_text", df[comment_col].astype(str))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--comment-col", default="comment")
    p.add_argument("--label-col", default="label")
    p.add_argument("--out-dir", default="data/processed_absa")
    p.add_argument("--peek", action="store_true", help="chỉ in vài dòng đầu để kiểm tra định dạng")
    args = p.parse_args()

    frames = {k: pd.read_csv(getattr(args, k)) for k in ("train", "val", "test")}
    if args.peek:
        print(frames["train"][[args.comment_col, args.label_col]].head(5).to_string())
        print(build(frames["train"].head(5), args.comment_col, args.label_col, ASPECTS_DEFAULT).to_string())
        return
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, df in frames.items():
        res = build(df, args.comment_col, args.label_col, ASPECTS_DEFAULT)
        res.to_csv(out_dir / f"{k}.csv", index=False, encoding="utf-8-sig")
        print(k, len(res), "mẫu | tỉ lệ khác None theo khía cạnh:")
        print((res[ASPECTS_DEFAULT] > 0).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
