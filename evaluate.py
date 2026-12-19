import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.utils.sentiment_utils import cls_metrics, preds_dataframe

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
CLASS_F1 = ["f1_neg", "f1_neu", "f1_pos"]

MAIN_TABLE = [
    ("baseline_tfidf_word", "TF-IDF + Logistic Regression"),
    ("bilstm", "BiLSTM + PhoW2V (attention)"),
    ("phobert", "PhoBERT-base-v2"),
]
ABLATION_SEGMENTATION = [
    ("TF-IDF + LR", "baseline_tfidf_word", "baseline_tfidf_syllable"),
    ("BiLSTM + PhoW2V", "bilstm", "bilstm_syllable"),
    ("PhoBERT", "phobert_word_nopunct", "phobert_syllable"),
]
# clean_no_accent là clean_word_nopunct đã bỏ dấu, nên mốc có dấu của PhoBERT là phobert_word_nopunct
# (không phải phobert, vốn dùng clean_word_keep_punct) để ΔF1 chỉ phản ánh việc bỏ dấu.
ABLATION_ACCENT = [
    ("TF-IDF + LR", "baseline_tfidf_word", "baseline_tfidf_no_accent"),
    ("BiLSTM + PhoW2V", "bilstm", "bilstm_noaccent"),
    ("PhoBERT", "phobert_word_nopunct", "phobert_noaccent"),
]
BILSTM_VARIANTS = [
    ("bilstm", "PhoW2V, attention pooling"),
    ("bilstm_pool_mean", "PhoW2V, mean pooling"),
    ("bilstm_pool_max", "PhoW2V, max pooling"),
    ("bilstm_pool_last", "PhoW2V, last hidden state"),
    ("bilstm_frozen", "PhoW2V đóng băng"),
    ("bilstm_random", "Embedding khởi tạo ngẫu nhiên"),
]


def split_seed(name, default_seed):
    m = re.fullmatch(r"(.+)_s(\d+)", name)
    if m:
        return m.group(1), int(m.group(2))
    return name, default_seed


def seed_from_json(log_dir, name):
    p = Path(log_dir) / f"{name}_metrics.json"
    if p.exists():
        try:
            return int(json.loads(p.read_text(encoding="utf-8")).get("cfg", {}).get("seed", 42))
        except (ValueError, json.JSONDecodeError):
            pass
    return 42


def metrics_from_csv(path):
    d = pd.read_csv(path)
    if not {"true_label", "pred_label"} <= set(d.columns):
        return None  # không phải dự đoán 3 lớp (vd. absa_test_preds.csv lưu cặp khía cạnh)
    y, p = d["true_label"].astype(int), d["pred_label"].astype(int)
    m = cls_metrics(y, p)
    per = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    m.update(dict(zip(CLASS_F1, map(float, per))))
    return m


def collect_runs(log_dir="logs"):
    runs = {}
    for f in glob.glob(str(Path(log_dir) / "*_test_preds.csv")):
        name = Path(f).name[: -len("_test_preds.csv")]
        m = metrics_from_csv(f)
        if m is not None:
            runs[name] = m
    for f in glob.glob(str(Path(log_dir) / "*_metrics.json")):
        name = Path(f).name[: -len("_metrics.json")]
        if name in runs:
            continue
        test = json.loads(Path(f).read_text(encoding="utf-8")).get("test")
        if isinstance(test, dict) and all(k in test for k in METRICS):
            runs[name] = {k: float(test[k]) for k in METRICS + CLASS_F1 if k in test}
    rows = []
    for name, m in runs.items():
        base, seed = split_seed(name, seed_from_json(log_dir, name))
        rows.append({"run": name, "base": base, "seed": seed, **m})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["has_suffix"] = df["run"] != df["base"]
    df = df.sort_values("has_suffix").drop_duplicates(["base", "seed"], keep="last")
    return df.drop(columns="has_suffix").sort_values(["base", "seed"]).reset_index(drop=True)


def aggregate(df):
    cols = [c for c in METRICS + CLASS_F1 if c in df]
    g = df.groupby("base")[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).fillna(0.0).add_suffix("_std"))
    out = out.join(g.count().add_suffix("_n"))
    out["n_seeds"] = df.groupby("base").size()
    return out


def fmt(agg, base, metric, pct=True):
    if base not in agg.index or pd.isna(agg.loc[base].get(f"{metric}_mean", np.nan)):
        return "–"
    mean = agg.loc[base, f"{metric}_mean"]
    std = agg.loc[base, f"{metric}_std"]
    n_col = f"{metric}_n"
    n = agg.loc[base, n_col] if n_col in agg.columns else agg.loc[base, "n_seeds"]
    k = 100 if pct else 1
    return f"{mean * k:.2f} ± {std * k:.2f}" if n > 1 else f"{mean * k:.2f}"


def main_table(agg):
    rows = []
    for base, label in MAIN_TABLE:
        rows.append({"Mô hình": label, "Acc": fmt(agg, base, "accuracy"),
                     "Macro-P": fmt(agg, base, "macro_precision"), "Macro-R": fmt(agg, base, "macro_recall"),
                     "Macro-F1": fmt(agg, base, "macro_f1"), "F1-Neu": fmt(agg, base, "f1_neu"),
                     "#seed": int(agg.loc[base, "n_seeds"]) if base in agg.index else 0})
    return pd.DataFrame(rows)


def ablation_table(agg, spec, col_a, col_b):
    rows = []
    for label, a, b in spec:
        row = {"Mô hình": label, f"{col_a} Acc": fmt(agg, a, "accuracy"), f"{col_a} F1": fmt(agg, a, "macro_f1"),
               f"{col_b} Acc": fmt(agg, b, "accuracy"), f"{col_b} F1": fmt(agg, b, "macro_f1"), "ΔF1": "–"}
        if a in agg.index and b in agg.index:
            row["ΔF1"] = f"{(agg.loc[b, 'macro_f1_mean'] - agg.loc[a, 'macro_f1_mean']) * 100:+.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def variants_table(agg):
    rows = [{"Biến thể BiLSTM": label, "Acc": fmt(agg, base, "accuracy"), "Macro-F1": fmt(agg, base, "macro_f1"),
             "F1-Neu": fmt(agg, base, "f1_neu"), "#seed": int(agg.loc[base, "n_seeds"])}
            for base, label in BILSTM_VARIANTS if base in agg.index]
    return pd.DataFrame(rows)


def to_latex(df, caption, label):
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(v).replace("±", r"$\pm$") for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines).replace("Δ", r"$\Delta$").replace("#", r"\#").replace("(%)", r"(\%)")


def export_test_preds(
    test_csv="data/processed/test.csv",
    log_dir="logs",
    bilstm_ckpt="models/checkpoints/bilstm.pt",
    phobert_ckpt="models/checkpoints/phobert.pt",
    hub_repo="HQH56/phobert-base-v2-vsfc",
    batch_size=64,
):
    """Tái tạo logs/bilstm_test_preds.csv và logs/phobert_test_preds.csv từ checkpoint có sẵn.

    Không ghi đè bất kỳ file *_metrics.json nào.
    """
    from src.models.bilstm import load_for_inference as load_bilstm, predict_texts as predict_bilstm
    from src.models.phobert import (
        get_device,
        load_for_inference as load_phobert,
        load_from_hub,
        predict_texts as predict_phobert,
    )

    test_path = Path(test_csv)
    if not test_path.exists():
        raise FileNotFoundError(f"Không tìm thấy '{test_path.as_posix()}'. Hãy chạy data/prepare_dataset.py trước.")

    df = pd.read_csv(test_path)
    y_true = df["label"].astype(int).to_numpy()
    raw_texts = df["raw_text"].fillna("").astype(str).tolist()
    device = get_device()
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. BiLSTM
    b_path = Path(bilstm_ckpt)
    if b_path.exists() and b_path.with_suffix(".vocab.json").exists():
        b_model, b_vocab, b_cfg = load_bilstm(str(b_path), device)
        b_col = b_cfg.get("text_col", "clean_word_nopunct")
        b_texts = df[b_col].fillna("").astype(str).tolist()
        max_len = int(b_cfg.get("max_length", 100))
        chunks = [
            predict_bilstm(b_model, b_vocab, b_texts[i : i + batch_size], device, max_len)
            for i in range(0, len(b_texts), batch_size)
        ]
        b_probs = np.vstack(chunks)
        out_b = out_dir / "bilstm_test_preds.csv"
        preds_dataframe(raw_texts, b_texts, y_true, b_probs).to_csv(out_b, index=False, encoding="utf-8-sig")
        bm = cls_metrics(y_true, b_probs.argmax(1))
        print(f"Đã xuất {out_b.as_posix()} | acc={bm['accuracy']:.4f} macro-F1={bm['macro_f1']:.4f} f1_neu={bm['f1_neu']:.4f}")
    else:
        print(f"[Bỏ qua] Không thấy BiLSTM checkpoint tại '{b_path.as_posix()}' (+ .vocab.json).")

    # 2. PhoBERT (ưu tiên local .pt, fallback Hub)
    p_pack = None
    p_path = Path(phobert_ckpt)
    if p_path.exists():
        p_pack = load_phobert(str(p_path), device)
    elif hub_repo:
        loaded = load_from_hub(hub_repo, device, need_phobert=True, need_absa=False)
        p_pack = loaded.get("phobert")

    if p_pack is not None:
        p_model, p_tok, p_cfg = p_pack
        p_col = p_cfg.get("text_col", "clean_word_keep_punct")
        p_texts = df[p_col].fillna("").astype(str).tolist()
        max_len = int(p_cfg.get("max_length", 128))
        chunks = [
            predict_phobert(p_model, p_tok, p_texts[i : i + batch_size], device, max_len)
            for i in range(0, len(p_texts), batch_size)
        ]
        p_probs = np.vstack(chunks)
        out_p = out_dir / "phobert_test_preds.csv"
        preds_dataframe(raw_texts, p_texts, y_true, p_probs).to_csv(out_p, index=False, encoding="utf-8-sig")
        pm = cls_metrics(y_true, p_probs.argmax(1))
        print(f"Đã xuất {out_p.as_posix()} | acc={pm['accuracy']:.4f} macro-F1={pm['macro_f1']:.4f} f1_neu={pm['f1_neu']:.4f}")
    else:
        print(f"[Bỏ qua] Không tìm được PhoBERT checkpoint local ('{p_path.as_posix()}') hoặc Hub ('{hub_repo}').")


def main():
    p = argparse.ArgumentParser(description="Build result tables from logs/")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--latex", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--export-test-preds", action="store_true",
                   help="Tái tạo logs/{bilstm,phobert}_test_preds.csv từ checkpoint có sẵn trước khi tổng hợp.")
    p.add_argument("--test-csv", default="data/processed/test.csv")
    p.add_argument("--bilstm-ckpt", default="models/checkpoints/bilstm.pt")
    p.add_argument("--phobert-ckpt", default="models/checkpoints/phobert.pt")
    p.add_argument("--hub-repo", default="HQH56/phobert-base-v2-vsfc", help="Đặt '' để tắt fallback Hub.")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    if args.export_test_preds:
        export_test_preds(
            test_csv=args.test_csv,
            log_dir=args.log_dir,
            bilstm_ckpt=args.bilstm_ckpt,
            phobert_ckpt=args.phobert_ckpt,
            hub_repo=args.hub_repo,
            batch_size=args.batch_size,
        )

    df = collect_runs(args.log_dir)
    if df.empty:
        raise SystemExit(f"Không có kết quả nào trong {args.log_dir}/")
    agg = aggregate(df)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    tables = [
        ("Bảng 1. Kết quả chính trên tập Test UIT-VSFC (%)", main_table(agg), "tab:main"),
        ("Bảng 2. Ablation 1 – Tách từ (Word) vs. Âm tiết (Syllable) (%)",
         ablation_table(agg, ABLATION_SEGMENTATION, "Word", "Syllable"), "tab:abl_seg"),
        ("Bảng 3. Ablation 2 – Có dấu vs. Không dấu (%)",
         ablation_table(agg, ABLATION_ACCENT, "Có dấu", "Không dấu"), "tab:abl_accent"),
        ("Bảng 4. Các biến thể BiLSTM (%)", variants_table(agg), "tab:bilstm_variants"),
    ]
    for title, table, label in tables:
        if table.empty:
            continue
        print(f"\n{title}\n" + table.to_string(index=False))
        if args.latex:
            print("\n" + to_latex(table, title.split(". ", 1)[1], label))

    if args.all:
        print("\nChi tiết từng lần chạy:")
        print(df.set_index("run").drop(columns="base").round(4).to_string())

    out = Path(args.log_dir) / "results_summary.csv"
    agg.round(4).to_csv(out, encoding="utf-8-sig")
    print(f"\nĐã lưu bảng tổng hợp: {out}")


if __name__ == "__main__":
    main()
