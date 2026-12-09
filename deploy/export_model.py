"""Xuất phobert.pt và absa.pt thành một thư mục có thể đưa lên HuggingFace Hub.

    python deploy/export_model.py

Thư mục đầu ra gồm sentiment.safetensors, absa.safetensors, heads.json, cấu hình encoder, tokenizer
và model card, đủ để dựng lại mô hình mà không cần truy cập repo gated vinai/phobert-base-v2.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

HEAD_KEYS = ["model_name", "text_col", "max_length", "dropout", "aspects", "n_states", "mode"]


def export_checkpoint(ckpt_path, out_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    save_file({k: v.contiguous() for k, v in ck["state_dict"].items()}, str(out_path))
    return {k: ck["cfg"][k] for k in HEAD_KEYS if k in ck["cfg"]}


def model_card(heads, sent, absa, github):
    s, a = sent["test"], absa["test"]
    aspects = ", ".join(heads["absa"]["aspects"])
    return f"""---
license: agpl-3.0
language: vi
base_model: vinai/phobert-base-v2
pipeline_tag: text-classification
---

# PhoBERT-base-v2 tinh chỉnh trên UIT-VSFC

Hai mô hình tinh chỉnh từ `vinai/phobert-base-v2` trên bộ phản hồi sinh viên UIT-VSFC
(Bài tập lớn Học sâu, Nhóm 18, Đề tài 06).

| File | Tác vụ | Kết quả trên tập test |
|---|---|---|
| `sentiment.safetensors` | Cảm xúc 3 lớp (Negative, Neutral, Positive) | Accuracy {s['accuracy'] * 100:.2f}, Macro-F1 {s['macro_f1'] * 100:.2f} |
| `absa.safetensors` | Cặp (chủ đề, cảm xúc), chủ đề: {aspects} | Pair-F1 {a['pair_f1'] * 100:.2f}, Accuracy chủ đề {a['topic_acc'] * 100:.2f} |

Kiến trúc: encoder PhoBERT, vector `<s>` qua dropout và một lớp tuyến tính
(ABSA: 4 đầu x 4 trạng thái None/Negative/Neutral/Positive). `heads.json` ghi số đầu ra và độ dài tối đa.

Đầu vào phải được tiền xử lý giống lúc huấn luyện (cột `clean_word_keep_punct`: chuẩn hóa, tách từ PyVi,
giữ dấu câu), xem `src/preprocessing/cleaner.py` trong mã nguồn.

Mã nguồn và demo Gradio: {github}
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sentiment-ckpt", default="models/checkpoints/phobert.pt")
    p.add_argument("--absa-ckpt", default="models/checkpoints/absa.pt")
    p.add_argument("--out", default="models/checkpoints/hub_export")
    p.add_argument("--github", default="https://github.com/dungxnguyen666/dl-nhom18-team_nghien-vietnamese-sentiment-analysis")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    heads = {
        "sentiment": export_checkpoint(args.sentiment_ckpt, out / "sentiment.safetensors"),
        "absa": export_checkpoint(args.absa_ckpt, out / "absa.safetensors"),
    }
    heads["sentiment"]["n_outputs"] = 3
    heads["absa"]["n_outputs"] = len(heads["absa"]["aspects"]) * heads["absa"]["n_states"]
    (out / "heads.json").write_text(json.dumps(heads, indent=1, ensure_ascii=False), encoding="utf-8")

    base = heads["sentiment"]["model_name"]
    AutoConfig.from_pretrained(base).save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)

    sent = json.loads(Path("logs/phobert_metrics.json").read_text(encoding="utf-8"))
    absa = json.loads(Path("logs/absa_metrics.json").read_text(encoding="utf-8"))
    (out / "README.md").write_text(model_card(heads, sent, absa, args.github), encoding="utf-8")
    for f in sorted(out.iterdir()):
        print(f"{f.name:<28} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
