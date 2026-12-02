"""Công cụ phân tích lỗi cho notebooks/02_error_analysis.ipynb (TV3).

Đọc các file logs/<model>_test_preds.csv (cột: sentence, clean_sentence, true_label, pred_label,
prob_neg, prob_neu, prob_pos, is_correct) và gắn cờ các nhóm lỗi kinh điển: câu mỉa mai, câu hai vế
khen-chê đối lập, teencode, văn bản không dấu.

Các cờ là HEURISTIC (luật đơn giản) để lọc ứng viên cho việc đọc tay - không phải nhãn chuẩn.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.utils.sentiment_utils import SENTIMENT_NAMES, cls_metrics

CONTRAST_MARKERS = ["nhưng", "nhưng mà", "tuy nhiên", "tuy", "mặc dù", "dù", "song", "ngoại trừ", "chỉ có điều"]
SARCASM_CUES = ["thật là", "hay thật", "giỏi thật", "tuyệt vời quá", "hay quá", "đỉnh thật", "quá tuyệt",
                "cảm ơn nhé", "cảm ơn vì", "ghê", "ha ha", "haha", "=))", ":))", "😂", "🙄"]
TEENCODE = {"k", "ko", "kh", "khg", "hok", "hông", "dc", "đc", "vs", "j", "ntn", "z", "zậy", "oke", "okie",
            "bt", "mn", "m.n", "sv", "gv", "thik", "iu", "wa", "qá", "bít", "r", "rùi", "trg", "cx", "cũg"}
_DIACRITICS = set("àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ")


def _norm(text):
    """Bỏ dấu gạch dưới do tách từ PyVi (tuyệt_vời -> tuyệt vời) và hạ chữ thường."""
    return str(text).replace("_", " ").lower()


def has_contrast(text):
    t = f" {_norm(text)} "
    return any(f" {m} " in t for m in CONTRAST_MARKERS)


def has_sarcasm_cue(text):
    t = _norm(text)
    return any(c in t for c in SARCASM_CUES)


def has_teencode(text):
    toks = set(re.findall(r"[\w.]+", _norm(text)))
    return len(toks & TEENCODE) > 0


def is_no_accent(text, min_words=4):
    """Câu đủ dài mà không có chữ cái nào mang dấu tiếng Việt -> nhiều khả năng viết không dấu."""
    t = _norm(text)
    return len(t.split()) >= min_words and not any(ch in _DIACRITICS for ch in t)


def load_preds(path_by_model):
    """{'phobert': 'logs/phobert_test_preds.csv', ...} -> {tên: DataFrame đã gắn cờ}."""
    out = {}
    for name, path in path_by_model.items():
        df = pd.read_csv(path)
        df["is_correct"] = df["true_label"] == df["pred_label"]
        out[name] = add_flags(df)
    return out


def add_flags(df, text_col="sentence"):
    df = df.copy()
    df["n_words"] = df[text_col].astype(str).str.split().str.len()
    df["flag_contrast"] = df[text_col].map(has_contrast)
    df["flag_sarcasm"] = df[text_col].map(has_sarcasm_cue)
    df["flag_teencode"] = df[text_col].map(has_teencode)
    df["flag_no_accent"] = df[text_col].map(is_no_accent)
    df["confidence"] = df[["prob_neg", "prob_neu", "prob_pos"]].max(axis=1)
    return df


def compare_models(dfs):
    """Bảng Accuracy / Macro-P / Macro-R / Macro-F1 của các mô hình."""
    rows = {name: cls_metrics(df["true_label"], df["pred_label"]) for name, df in dfs.items()}
    return pd.DataFrame(rows).T.round(4)


def report_text(df):
    return classification_report(df["true_label"], df["pred_label"], target_names=SENTIMENT_NAMES,
                                 digits=4, zero_division=0)


def confusion(df, normalize=False):
    cm = confusion_matrix(df["true_label"], df["pred_label"], labels=[0, 1, 2])
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    return cm


def plot_confusion(df, title="", normalize=False, ax=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    cm = confusion(df, normalize)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), SENTIMENT_NAMES)
    ax.set_yticks(range(3), SENTIMENT_NAMES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    return ax


def error_rate_by_flag(dfs):
    """Tỉ lệ lỗi theo từng nhóm câu (có cờ / không có cờ) cho mỗi mô hình."""
    flags = ["flag_contrast", "flag_sarcasm", "flag_teencode", "flag_no_accent"]
    rows = []
    for name, df in dfs.items():
        for f in flags:
            for val in (True, False):
                sub = df[df[f] == val]
                rows.append({"model": name, "flag": f, "has_flag": val, "n": len(sub),
                             "error_rate": round(1 - sub["is_correct"].mean(), 4) if len(sub) else np.nan})
    return pd.DataFrame(rows)


def error_rate_by_length(df, bins=(0, 5, 10, 20, 40, 1000)):
    b = pd.cut(df["n_words"], bins=list(bins))
    return df.groupby(b, observed=True)["is_correct"].agg(n="size", error_rate=lambda s: round(1 - s.mean(), 4))


def sample_errors(df, n=15, true_label=None, pred_label=None, flag=None, seed=42):
    """Lấy n câu sai ngẫu nhiên, có thể lọc theo nhãn thật / nhãn dự đoán / một cờ."""
    sub = df[~df["is_correct"]]
    if true_label is not None:
        sub = sub[sub["true_label"] == true_label]
    if pred_label is not None:
        sub = sub[sub["pred_label"] == pred_label]
    if flag is not None:
        sub = sub[sub[flag]]
    cols = ["sentence", "true_label", "pred_label", "confidence"]
    return sub.sample(min(n, len(sub)), random_state=seed)[cols] if len(sub) else sub[cols]


def sarcasm_candidates(df):
    """Câu nhãn Negative bị đoán Positive (hoặc ngược lại) có dấu hiệu mỉa mai/hai vế."""
    flip = ((df["true_label"] == 0) & (df["pred_label"] == 2)) | ((df["true_label"] == 2) & (df["pred_label"] == 0))
    return df[flip & (df["flag_sarcasm"] | df["flag_contrast"])][["sentence", "true_label", "pred_label", "confidence"]]


def disagreement(dfs, winner, losers):
    """Câu mà `winner` đúng còn tất cả `losers` đều sai: cho thấy PhoBERT hơn baseline ở đâu."""
    mask = dfs[winner]["is_correct"].copy()
    for m in losers:
        mask &= ~dfs[m]["is_correct"]
    return dfs[winner][mask][["sentence", "true_label", "pred_label", "confidence"]]


def attach_column(dfs, test_csv, col="topic"):
    """Gắn cột (vd. topic) từ data/processed/test.csv vào các bảng dự đoán.

    Các file logs/*_test_preds.csv giữ nguyên thứ tự dòng của test.csv nên ghép theo vị trí.
    """
    extra = pd.read_csv(test_csv)[col].to_numpy()
    for name, df in dfs.items():
        if len(df) != len(extra):
            raise ValueError(f"{name}: {len(df)} dòng nhưng test.csv có {len(extra)} dòng")
        df[col] = extra
    return dfs


def error_rate_by_col(dfs, col="topic"):
    """Tỉ lệ lỗi và số mẫu theo một cột phân nhóm (bảng: hàng = nhóm, cột = mô hình)."""
    rows = []
    for name, df in dfs.items():
        g = df.groupby(col)["is_correct"].agg(n="size", error_rate=lambda s: 1 - s.mean())
        g["model"] = name
        rows.append(g.reset_index())
    out = pd.concat(rows)
    return out.pivot_table(index=col, columns="model", values="error_rate").round(4).join(
        out.groupby(col)["n"].first())
