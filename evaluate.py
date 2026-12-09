import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.utils.sentiment_utils import cls_metrics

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
            runs[name] = {k: float(test[k]) for k in METRICS}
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
    out["n_seeds"] = df.groupby("base").size()
    return out


def fmt(agg, base, metric, pct=True):
    if base not in agg.index or pd.isna(agg.loc[base].get(f"{metric}_mean", np.nan)):
        return "–"
    mean, std, n = agg.loc[base, f"{metric}_mean"], agg.loc[base, f"{metric}_std"], agg.loc[base, "n_seeds"]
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


def main():
    p = argparse.ArgumentParser(description="Build result tables from logs/")
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--latex", action="store_true")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()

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
