import argparse
import os
import sys
import pandas as pd
from tqdm import tqdm

# Thêm đường dẫn gốc để import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocessing.cleaner import VietnameseTextCleaner


def _load_vsfc_from_hf():
    from datasets import load_dataset

    print("⏳ Đang tải UIT-VSFC từ HuggingFace (repo Parquet chuẩn: tridm/UIT-VSFC)...")
    # tridm/UIT-VSFC chứa đúng nguyên bản UIT-VSFC dạng Parquet, tương thích datasets >= 3.0
    try:
        return load_dataset("tridm/UIT-VSFC")
    except Exception as e:
        print(f"⚠️ Thử tải từ uitnlp/vietnamese_students_feedback (trust_remote_code=True)... ({e})")
        return load_dataset("uitnlp/vietnamese_students_feedback", trust_remote_code=True)


def prepare_vsfc_dataset(
    raw_dir: str = "data/raw",
    output_dir: str = "data/processed",
    force: bool = False,
) -> None:
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Khởi tạo các bộ clean theo từng cấu hình
    cleaner_nopunct = VietnameseTextCleaner(lowercase=True, keep_punctuation=False, use_word_segmentation=True)
    cleaner_keep_punct = VietnameseTextCleaner(lowercase=False, keep_punctuation=True, use_word_segmentation=True)
    cleaner_syllable = VietnameseTextCleaner(lowercase=True, keep_punctuation=False, use_word_segmentation=False)
    cleaner_no_accent = VietnameseTextCleaner(lowercase=True, keep_punctuation=False, use_word_segmentation=True)

    splits = {
        "train": "train.csv",
        "validation": "val.csv",
        "test": "test.csv",
    }

    use_local_raw = not force and all(
        os.path.exists(os.path.join(raw_dir, fn)) for fn in splits.values()
    )
    if use_local_raw:
        print(f"📁 Đang đọc dữ liệu thô có sẵn từ {raw_dir}/ (dùng --force để tải lại từ HuggingFace).")
        raw_dataset = None
    else:
        raw_dataset = _load_vsfc_from_hf()

    label_map = {"negative": 0, "neutral": 1, "positive": 2}

    for hf_split, out_filename in splits.items():
        print(f"\n🔄 Đang xử lý tập: {hf_split} -> {out_filename}")
        raw_csv_path = os.path.join(raw_dir, out_filename)

        if use_local_raw:
            df_raw = pd.read_csv(raw_csv_path)
        else:
            df_raw = pd.DataFrame(raw_dataset[hf_split])
            # 1. Lưu bản raw nguyên gốc vào data/raw/
            df_raw.to_csv(raw_csv_path, index=False, encoding="utf-8-sig")
            print(f"📁 Đã lưu dữ liệu thô -> {raw_csv_path}")

        # Lấy tên cột văn bản và nhãn tương ứng
        text_col = "sentence" if "sentence" in df_raw.columns else "Sentence"
        raw_texts = df_raw[text_col].tolist()

        if "Encoded_sentiment" in df_raw.columns:
            labels = df_raw["Encoded_sentiment"].tolist()
        elif "sentiment" in df_raw.columns or "Sentiment" in df_raw.columns:
            sent_col = "sentiment" if "sentiment" in df_raw.columns else "Sentiment"
            vals = df_raw[sent_col].tolist()
            if vals and isinstance(vals[0], str):
                labels = [label_map.get(str(s).lower().strip(), 1) for s in vals]
            else:
                labels = vals
        else:
            labels = df_raw["label"].tolist()

        clean_word_nopunct = []
        clean_word_keep_punct = []
        clean_syllable = []
        clean_no_accent = []

        for text in tqdm(raw_texts, desc=f"Tiền xử lý {hf_split}"):
            text_str = str(text) if text is not None and pd.notna(text) else ""
            clean_word_nopunct.append(cleaner_nopunct.clean(text_str))
            clean_word_keep_punct.append(cleaner_keep_punct.clean(text_str))
            clean_syllable.append(cleaner_syllable.clean(text_str))
            clean_no_accent.append(cleaner_no_accent.clean(text_str, remove_accents=True))

        df_dict = {
            "raw_text": raw_texts,
            "clean_word_nopunct": clean_word_nopunct,
            "clean_word_keep_punct": clean_word_keep_punct,
            "clean_syllable": clean_syllable,
            "clean_no_accent": clean_no_accent,
            "label": labels,
        }

        # Lưu thêm thông tin topic cho bài toán mở rộng ABSA nếu có
        if "Topic" in df_raw.columns:
            df_dict["topic"] = df_raw["Topic"].tolist()
        elif "topic" in df_raw.columns:
            df_dict["topic"] = df_raw["topic"].tolist()

        if "Encoded_topic" in df_raw.columns:
            df_dict["encoded_topic"] = df_raw["Encoded_topic"].tolist()
        elif "encoded_topic" in df_raw.columns:
            df_dict["encoded_topic"] = df_raw["encoded_topic"].tolist()

        df = pd.DataFrame(df_dict)

        # Lọc bỏ các dòng có text rỗng sau khi làm sạch
        initial_len = len(df)
        df = df[df["clean_word_nopunct"].str.len() > 0].reset_index(drop=True)
        if len(df) < initial_len:
            print(f"⚠️ Đã loại bỏ {initial_len - len(df)} mẫu rỗng.")

        out_path = os.path.join(output_dir, out_filename)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"✅ Đã xuất {out_path} ({len(df)} mẫu)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tiền xử lý tập dữ liệu UIT-VSFC thành 6 cột chuẩn")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--force", action="store_true", help="Tải lại từ HuggingFace kể cả khi đã có data/raw/*.csv")
    args = parser.parse_args()
    prepare_vsfc_dataset(raw_dir=args.raw_dir, output_dir=args.output_dir, force=args.force)
