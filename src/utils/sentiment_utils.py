"""Tiện ích dùng chung cho PhoBERT, BiLSTM, ABSA và phân tích lỗi.

Chỉ phụ thuộc numpy / pandas / scikit-learn nên kiểm thử được mà không cần GPU.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

SENTIMENT_NAMES = ["Negative", "Neutral", "Positive"]          # 0, 1, 2
ASPECT_STATES = ["None", "Negative", "Neutral", "Positive"]    # 0, 1, 2, 3
_STATE_TO_ID = {"negative": 1, "neutral": 2, "positive": 3}


def set_seed(seed=42):
    """Import muộn để module này không phụ thuộc torch khi chỉ dùng độ đo."""
    from src.utils.seed import set_seed as _set_seed
    _set_seed(seed)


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
    """Accuracy + Macro-Precision/Recall/F1 + F1 từng lớp (độ đo bắt buộc của đề)."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "f1_neg": float(per[0]),
        "f1_neu": float(per[1]),
        "f1_pos": float(per[2]),
    }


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

    Đã đối chiếu với cấu trúc bộ UIT-ViSFD (`visolex/ViSFD`). Nếu một khía cạnh xuất hiện nhiều lần, giá trị cuối cùng được giữ.
    """
    out = {a: 0 for a in aspects}
    if not isinstance(label, str):
        return out
    for asp, st in _PAIR_RE.findall(label):
        asp = asp.strip().upper()
        if asp in out:
            out[asp] = _STATE_TO_ID[st.lower()]
    return out


def vsfc_to_aspect_matrix(topic_ids, sentiment, n_topics):
    """(topic, cảm xúc 0/1/2) -> ma trận (n, n_topics) trạng thái 0..3.

    Chủ đề của câu mang trạng thái cảm xúc+1 (1 Neg, 2 Neu, 3 Pos); các chủ đề còn lại là 0 (None).
    """
    topic_ids = np.asarray(topic_ids).astype(int)
    sentiment = np.asarray(sentiment).astype(int)
    y = np.zeros((len(topic_ids), n_topics), dtype=np.int64)
    y[np.arange(len(topic_ids)), topic_ids] = sentiment + 1
    return y


def decode_single(probs, detect_probs=None):
    """probs (n, N, 4) -> ma trận (n, N) có đúng một phần tử khác 0 mỗi hàng.

    Chủ đề = khía cạnh có xác suất 'có nhắc tới' lớn nhất; cảm xúc = lớp lớn nhất trong 3 lớp còn lại.
    """
    probs = np.asarray(probs)
    exist = 1.0 - probs[:, :, 0]
    if detect_probs is not None:
        exist = 0.5 * exist + 0.5 * np.asarray(detect_probs)
    topic = exist.argmax(1)
    sent = probs[np.arange(len(probs)), topic, 1:].argmax(1) + 1
    out = np.zeros(probs.shape[:2], dtype=np.int64)
    out[np.arange(len(probs)), topic] = sent
    return out


def decode_multi(probs, detect_probs=None, threshold=0.5, fallback_single=True, min_fallback=0.25):
    """Giải mã đa khía cạnh: kích hoạt mọi khía cạnh có xác suất tồn tại >= threshold.

    - probs: (n, N, 4) xác suất 4 trạng thái (None, Neg, Neu, Pos).
    - detect_probs: (n, N) xác suất từ đầu Aspect Detection (nếu có); kết hợp trung bình với (1 - p_None).
    - fallback_single: nếu không khía cạnh nào >= threshold, chọn khía cạnh cao nhất (nếu >= min_fallback).
    """
    probs = np.asarray(probs)
    exist = 1.0 - probs[:, :, 0]
    if detect_probs is not None:
        exist = 0.5 * exist + 0.5 * np.asarray(detect_probs)
    sent = probs[:, :, 1:].argmax(-1) + 1
    active = exist >= threshold
    if fallback_single:
        empty = ~active.any(axis=1)
        if empty.any():
            best_j = exist[empty].argmax(axis=1)
            best_p = exist[empty, best_j]
            rows = np.where(empty)[0]
            keep = best_p >= min_fallback
            active[rows[keep], best_j[keep]] = True
    return np.where(active, sent, 0).astype(np.int64)


def top_attended_tokens(tokens, weights, top_k=3, skip_tokens=None):
    """Trích top_k từ có trọng số attention cao nhất (gộp BPE '@@', bỏ token đặc biệt và dấu câu)."""
    skip = set(skip_tokens or ("<s>", "</s>", "<pad>", "<unk>", ".", ",", "!", "?", ";", ":", "-", "..."))
    merged, cur_tok, cur_w = [], "", 0.0
    for tok, w in zip(tokens, weights):
        w = float(w)
        if tok.endswith("@@"):
            cur_tok += tok[:-2]
            cur_w += w
        else:
            full = cur_tok + tok
            total_w = cur_w + w
            cur_tok, cur_w = "", 0.0
            if full not in skip and any(ch.isalnum() for ch in full):
                merged.append((full.replace("_", " "), total_w))
    merged.sort(key=lambda x: x[1], reverse=True)
    return merged[:top_k]


def topic_metrics(y_true, y_pred):
    """Đo riêng chủ đề và cảm xúc cho ma trận một-chủ-đề-mỗi-câu."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    t_true, t_pred = (y_true > 0).argmax(1), (y_pred > 0).argmax(1)
    s_true, s_pred = y_true.max(1) - 1, y_pred.max(1) - 1
    return {"topic_acc": float((t_true == t_pred).mean()),
            "topic_macro_f1": float(f1_score(t_true, t_pred, average="macro", zero_division=0)),
            "sent_macro_f1": float(f1_score(s_true, s_pred, average="macro", zero_division=0))}
