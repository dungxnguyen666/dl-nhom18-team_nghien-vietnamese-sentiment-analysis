"""Baseline: TF-IDF + Logistic Regression.

TF-IDF chỉ fit trên Train, Val/Test chỉ transform. Cấu hình: ngram_range=(1, 2),
max_features=10000, class_weight='balanced'. Đầu vào là các cột đã tiền xử lý bởi
data/prepare_dataset.py nên không clean lại.

    python -m src.models.baseline_lr --text-mode word|syllable|no_accent
"""

import argparse
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.utils.metrics import (
    compute_metrics,
    export_error_analysis_csv,
    print_metrics_summary,
)
from src.utils.seed import set_seed

TEXT_COL_OPTIONS = {
    "word": "clean_word_nopunct",
    "syllable": "clean_syllable",     # Ablation 1
    "no_accent": "clean_no_accent",   # Ablation 2
}
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}


class BaselineTFIDFLogisticRegression:
    """TF-IDF (1,2)-gram + Logistic Regression cho phân loại cảm xúc 3 lớp.

    Các phương thức nhận văn bản đã tiền xử lý (vd. cột clean_word_nopunct).
    """

    def __init__(
        self,
        max_features: int = 10_000,
        ngram_range: Tuple[int, int] = (1, 2),
        c_param: float = 1.0,
        class_weight: str = "balanced",
        random_state: int = 42,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,  # tf -> 1 + log(tf)
        )
        self.classifier = LogisticRegression(
            C=c_param,
            max_iter=500,
            class_weight=class_weight,
            random_state=random_state,
            solver="lbfgs",
        )
        self.is_fitted = False

    def fit(
        self,
        train_texts: List[str],
        train_labels: Union[List[int], np.ndarray],
    ) -> "BaselineTFIDFLogisticRegression":
        x_train = self.vectorizer.fit_transform(train_texts)
        self.classifier.fit(x_train, train_labels)
        self.is_fitted = True
        return self

    def predict(self, texts: List[str]) -> np.ndarray:
        self._check_fitted()
        return self.classifier.predict(self.vectorizer.transform(texts))

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Xác suất [prob_neg, prob_neu, prob_pos]."""
        self._check_fitted()
        return self.classifier.predict_proba(self.vectorizer.transform(texts))

    def evaluate(
        self,
        texts: List[str],
        labels: Union[List[int], np.ndarray],
        raw_texts: Optional[List[str]] = None,
        export_csv_path: Optional[str] = None,
        split_name: str = "Test",
    ) -> Dict[str, float]:
        """Tính độ đo trên một tập; nếu có export_csv_path thì xuất file dự đoán."""
        probabilities = self.predict_proba(texts)
        y_pred = self.classifier.classes_[probabilities.argmax(axis=1)]

        metrics = compute_metrics(labels, y_pred)
        per_class_f1 = f1_score(labels, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
        metrics.update(
            {
                "f1_neg": float(per_class_f1[0]),
                "f1_neu": float(per_class_f1[1]),
                "f1_pos": float(per_class_f1[2]),
            }
        )
        print_metrics_summary(
            y_true=labels,
            y_pred=y_pred,
            model_name=f"Baseline TF-IDF + LR ({split_name})",
        )

        if export_csv_path:
            export_error_analysis_csv(
                sentences=raw_texts if raw_texts else texts,
                clean_sentences=texts,
                true_labels=list(labels),
                pred_labels=list(y_pred),
                probabilities=probabilities,
                output_path=export_csv_path,
            )

        return metrics

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(
                {"vectorizer": self.vectorizer, "classifier": self.classifier}, f
            )
        print(f"Đã lưu mô hình: {filepath}")

    def load(self, filepath: str) -> "BaselineTFIDFLogisticRegression":
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.vectorizer = data["vectorizer"]
            self.classifier = data["classifier"]
            self.is_fitted = True
        print(f"Đã tải mô hình: {filepath}")
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit, hãy gọi fit() trước.")


def run_baseline_training(
    config_path: str = "configs/config.yaml",
    text_mode: str = "word",
) -> Dict[str, float]:
    """Huấn luyện và đánh giá baseline; text_mode chọn cột đầu vào ('word' | 'syllable' | 'no_accent')."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"].get("seed", 42)
    set_seed(seed)

    train_df = pd.read_csv(cfg["paths"]["train_data"])
    val_df = pd.read_csv(cfg["paths"]["val_data"])
    test_df = pd.read_csv(cfg["paths"]["test_data"])

    text_col = TEXT_COL_OPTIONS.get(text_mode, "clean_word_nopunct")
    if text_col not in train_df.columns:
        raise ValueError(
            f"Cột '{text_col}' không tồn tại trong dữ liệu. "
            f"Các cột hiện có: {list(train_df.columns)}"
        )

    label_col = "label"
    raw_text_col = "raw_text"

    for df in [train_df, val_df, test_df]:
        df[text_col] = df[text_col].fillna("").astype(str)

    print(f"\nBaseline TF-IDF + LR | text mode: {text_mode} (cột '{text_col}') | "
          f"train/val/test = {len(train_df)}/{len(val_df)}/{len(test_df)}")

    print("Phân phối nhãn tập Train:")
    for lbl, name in LABEL_NAMES.items():
        count = (train_df[label_col] == lbl).sum()
        print(f"  {name} ({lbl}): {count:>5d} ({count / len(train_df) * 100:.1f}%)")

    model_cfg = cfg["models"]["baseline_tfidf"]
    model = BaselineTFIDFLogisticRegression(
        max_features=model_cfg.get("max_features", 10_000),
        ngram_range=tuple(model_cfg.get("ngram_range", [1, 2])),
        c_param=model_cfg.get("c_param", 1.0),
        class_weight=model_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )

    t_start = time.time()
    model.fit(
        train_texts=train_df[text_col].tolist(),
        train_labels=train_df[label_col].values,
    )
    print(f"Huấn luyện xong sau {time.time() - t_start:.2f}s")

    val_metrics = model.evaluate(
        texts=val_df[text_col].tolist(),
        labels=val_df[label_col].values,
        split_name="Validation",
    )

    logs_dir = cfg["paths"]["logs_dir"]
    os.makedirs(logs_dir, exist_ok=True)
    test_csv_path = os.path.join(logs_dir, f"baseline_tfidf_{text_mode}_test_preds.csv")
    test_metrics = model.evaluate(
        texts=test_df[text_col].tolist(),
        labels=test_df[label_col].values,
        raw_texts=test_df[raw_text_col].astype(str).tolist(),
        export_csv_path=test_csv_path,
        split_name="Test",
    )

    ckpt_dir = cfg["paths"]["checkpoints_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    save_path = os.path.join(ckpt_dir, f"baseline_tfidf_{text_mode}.pkl")
    model.save(save_path)

    metrics_path = os.path.join(logs_dir, f"baseline_tfidf_{text_mode}_metrics.json")
    payload = {
        "name": f"baseline_tfidf_{text_mode}",
        "val": val_metrics,
        "test": test_metrics,
        "cfg": {
            "text_mode": text_mode,
            "text_col": text_col,
            "max_features": model_cfg.get("max_features", 10_000),
            "ngram_range": list(model_cfg.get("ngram_range", [1, 2])),
            "c_param": model_cfg.get("c_param", 1.0),
            "class_weight": model_cfg.get("class_weight", "balanced"),
            "seed": seed,
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)

    print(f"\n[{text_mode}] Val macro-F1 {val_metrics['macro_f1']:.4f} | "
          f"Test macro-F1 {test_metrics['macro_f1']:.4f}")
    print(f"Đã lưu: {metrics_path}, {test_csv_path}")
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện baseline TF-IDF + Logistic Regression")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--text-mode", type=str, default="word",
        choices=list(TEXT_COL_OPTIONS.keys()),
        help="word (mặc định) | syllable (Ablation 1) | no_accent (Ablation 2)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        sys.exit(f"Không tìm thấy file cấu hình: {args.config}")
    run_baseline_training(config_path=args.config, text_mode=args.text_mode)
