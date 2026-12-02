"""Tiện ích dùng chung cho phần của TV3 (PhoBERT, ABSA, phân tích lỗi).

Chỉ phụ thuộc numpy / pandas / scikit-learn nên kiểm thử được mà không cần GPU.
"""
import random
import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

SENTIMENT_NAMES = ["Negative", "Neutral", "Positive"]          # 0, 1, 2
ASPECT_STATES = ["None", "Negative", "Neutral", "Positive"]    # 0, 1, 2, 3
_STATE_TO_ID = {"negative": 1, "neutral": 2, "positive": 3}


def set_seed(seed=42):
    """Cố định seed (python, numpy, torch); gọi thêm set_seed của nhóm nếu có."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        from src.utils.seed import set_seed as team_set_seed
        team_set_seed(seed)
    except Exception:
        pass


def balanced_class_weights(labels, n_classes, max_weight=None):
    """Trọng số lớp kiểu 'balanced' của sklearn: n_mẫu / (n_lớp_có_mặt * số_mẫu_của_lớp).

    Tính trên tập TRAIN. Lớp không xuất hiện được gán 1.0 (không ảnh hưởng vì không có mẫu).
    max_weight: chặn trên để tránh lớp quá hiếm làm loss mất ổn định (dùng cho ABSA).
    """
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = np.ones(n_classes)
    present = counts > 0
    w[present] = len(labels) / (present.sum() * counts[present])
    if max_weight:
        w = np.minimum(w, max_weight)
    return w.astype(np.float32)


def cls_metrics(y_true, y_pred):
    """Accuracy + Macro-Precision/Recall/F1 (độ đo bắt buộc của đề)."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p),
            "macro_recall": float(r), "macro_f1": float(f1)}


def pair_metrics(y_true, y_pred, aspects=None):
    """Độ đo ABSA trên ma trận (n_mẫu, n_khía_cạnh) với trạng thái 0..3 (0 = None).

    - pair_*: P/R/F1 micro trên các cặp (khía cạnh, cảm xúc); đúng khi khía cạnh VÀ cảm xúc cùng đúng.
    - detect_f1: F1 micro chỉ xét có/không nhắc tới khía cạnh (bỏ qua cảm xúc).
    - mean_macro_f1: trung bình theo khía cạnh của Macro-F1 trên 4 trạng thái.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    gold, pred = y_true > 0, y_pred > 0

    def prf(tp, n_pred, n_gold):
        p = tp / max(n_pred, 1)
        r = tp / max(n_gold, 1)
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    p, r, f = prf(int(((y_true == y_pred) & gold).sum()), int(pred.sum()), int(gold.sum()))
    _, _, df1 = prf(int((gold & pred).sum()), int(pred.sum()), int(gold.sum()))
    per_aspect = [float(f1_score(y_true[:, j], y_pred[:, j], average="macro", zero_division=0))
                  for j in range(y_true.shape[1])]
    out = {"pair_precision": p, "pair_recall": r, "pair_f1": f, "detect_f1": df1,
           "mean_macro_f1": float(np.mean(per_aspect))}
    if aspects:
        out["per_aspect_macro_f1"] = dict(zip(aspects, per_aspect))
    return out


def preds_dataframe(raw_texts, clean_texts, y_true, probs):
    """DataFrame đúng định dạng nhóm quy định cho logs/<model>_test_preds.csv."""
    probs = np.asarray(probs)
    pred = probs.argmax(1)
    y_true = np.asarray(y_true).astype(int)
    return pd.DataFrame({
        "sentence": list(raw_texts), "clean_sentence": list(clean_texts),
        "true_label": y_true, "pred_label": pred,
        "prob_neg": probs[:, 0], "prob_neu": probs[:, 1], "prob_pos": probs[:, 2],
        "is_correct": (pred == y_true),
    })


def pairs_to_str(states, aspects):
    """[0,3,0,1] -> 'CAMERA:Positive|PRICE:Negative' (rỗng nếu không có khía cạnh nào)."""
    return "|".join(f"{a}:{ASPECT_STATES[int(s)]}" for a, s in zip(aspects, states) if int(s) > 0)


def absa_preds_dataframe(raw_texts, clean_texts, y_true, y_pred, aspects):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return pd.DataFrame({
        "sentence": list(raw_texts), "clean_sentence": list(clean_texts),
        "true_pairs": [pairs_to_str(r, aspects) for r in y_true],
        "pred_pairs": [pairs_to_str(r, aspects) for r in y_pred],
        "n_gold": (y_true > 0).sum(1), "n_pred": (y_pred > 0).sum(1),
        "is_correct": (y_true == y_pred).all(1),
    })


_PAIR_RE = re.compile(r"\{?\s*([^#{};]+?)\s*#\s*(Negative|Neutral|Positive)\s*\}?", re.I)


def parse_visfd_label(label, aspects):
    """Đổi chuỗi nhãn kiểu '{CAMERA#Positive};{SER&ACC#Negative}' thành {khía_cạnh: 0..3}.

    LƯU Ý: định dạng này là giả định về file UIT-ViSFD gốc - hãy in thử vài dòng thật để kiểm tra.
    Nếu một khía cạnh xuất hiện nhiều lần, giá trị cuối cùng được giữ.
    """
    out = {a: 0 for a in aspects}
    if not isinstance(label, str):
        return out
    for asp, st in _PAIR_RE.findall(label):
        asp = asp.strip().upper()
        if asp in out:
            out[asp] = _STATE_TO_ID[st.lower()]
    return out


# --------------------------------------------------------------------------------------------
# ABSA-lite trên UIT-VSFC: mỗi câu có đúng 1 chủ đề (topic) và 1 nhãn cảm xúc
# --------------------------------------------------------------------------------------------
def vsfc_to_aspect_matrix(topic_ids, sentiment, n_topics):
    """(topic, cảm xúc 0/1/2) -> ma trận (n, n_topics) trạng thái 0..3.

    Chủ đề của câu mang trạng thái cảm xúc+1 (1 Neg, 2 Neu, 3 Pos); các chủ đề còn lại là 0 (None).
    """
    topic_ids = np.asarray(topic_ids).astype(int)
    sentiment = np.asarray(sentiment).astype(int)
    y = np.zeros((len(topic_ids), n_topics), dtype=np.int64)
    y[np.arange(len(topic_ids)), topic_ids] = sentiment + 1
    return y


def decode_single(probs):
    """probs (n, N, 4) -> ma trận (n, N) có đúng một phần tử khác 0 mỗi hàng.

    Chủ đề = khía cạnh có xác suất 'có nhắc tới' (1 - p_None) lớn nhất; cảm xúc = lớp lớn nhất trong 3 lớp còn lại.
    """
    probs = np.asarray(probs)
    topic = (1.0 - probs[:, :, 0]).argmax(1)
    sent = probs[np.arange(len(probs)), topic, 1:].argmax(1) + 1
    out = np.zeros(probs.shape[:2], dtype=np.int64)
    out[np.arange(len(probs)), topic] = sent
    return out


def topic_metrics(y_true, y_pred):
    """Đo riêng chủ đề và cảm xúc cho ma trận một-chủ-đề-mỗi-câu."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    t_true, t_pred = (y_true > 0).argmax(1), (y_pred > 0).argmax(1)
    s_true, s_pred = y_true.max(1) - 1, y_pred.max(1) - 1
    return {"topic_acc": float((t_true == t_pred).mean()),
            "topic_macro_f1": float(f1_score(t_true, t_pred, average="macro", zero_division=0)),
            "sent_macro_f1": float(f1_score(s_true, s_pred, average="macro", zero_division=0))}
