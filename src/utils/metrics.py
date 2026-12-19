import os
from typing import Dict, List, Union
import numpy as np
from sklearn.metrics import classification_report

from src.utils.sentiment_utils import cls_metrics, preds_dataframe


def compute_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
) -> Dict[str, float]:
    """Accuracy, Macro-Precision, Macro-Recall, Macro-F1 (gọi lại cls_metrics dùng chung)."""
    m = cls_metrics(y_true, y_pred)
    return {k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}


def print_evaluation_report(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    model_name: str = "Model",
) -> None:
    metrics = compute_metrics(y_true, y_pred)
    target_names = ["Negative (0)", "Neutral (1)", "Positive (2)"]
    print(f"\n{'=' * 20} KẾT QUẢ ĐÁNH GIÁ: {model_name} {'=' * 20}")
    print(f"Accuracy        : {metrics['accuracy']:.4f}")
    print(f"Macro-Precision : {metrics['macro_precision']:.4f}")
    print(f"Macro-Recall    : {metrics['macro_recall']:.4f}")
    print(f"Macro-F1 (Core) : {metrics['macro_f1']:.4f}")
    print("\nChi tiết từng lớp:")
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4, zero_division=0))


def export_test_predictions(
    sentences: List[str],
    clean_sentences: List[str],
    true_labels: List[int],
    pred_labels: List[int],
    probabilities: np.ndarray,
    output_path: str,
) -> None:
    """Cột: sentence, clean_sentence, true_label, pred_label, prob_neg, prob_neu, prob_pos, is_correct."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df = preds_dataframe(sentences, clean_sentences, true_labels, probabilities)
    df["pred_label"] = np.asarray(pred_labels).astype(int)
    df["is_correct"] = np.asarray(true_labels).astype(int) == df["pred_label"]
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Đã lưu {output_path} ({len(df)} dòng)")


print_metrics_summary = print_evaluation_report
export_error_analysis_csv = export_test_predictions
