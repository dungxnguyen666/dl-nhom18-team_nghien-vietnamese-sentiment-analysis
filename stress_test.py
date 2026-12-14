"""Stress-test độ bền mô hình với Teencode tổng hợp và Câu mỉa mai (không cần train lại).

    python stress_test.py --dry-run-teencode
    python stress_test.py --mode teencode
    python stress_test.py --mode sarcasm
    python stress_test.py --mode all --hub-repo ""
"""
import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.preprocessing.cleaner import VietnameseTextCleaner
from src.utils.metrics import compute_metrics

LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Ánh xạ ngược sạch (khớp DEFAULT_TEENCODE_DICT và data/teencode_dict.json trong cleaner.py).
STANDARD_TO_TEENCODE_DEFAULT: Dict[str, List[str]] = {
    "như thế nào": ["ntn"], "bình thường": ["bt", "bth"], "giảng viên": ["gv"], "sinh viên": ["sv"],
    "mọi người": ["mn"], "đăng ký": ["đk", "dk"], "không": ["ko", "k", "hong"], "được": ["đc", "dc"],
    "trước": ["trc"], "thích": ["thik"], "người": ["ng"], "với": ["vs"],
    "vậy": ["zậy", "z"], "gì": ["j"], "tốt": ["ok", "oke"],
}
STANDARD_TO_TEENCODE_EXTENDED: Dict[str, List[str]] = {
    "bây giờ": ["bh"], "cảm ơn": ["tks", "thanks"], "nhiều": ["nhiu", "nhìu"], "quá": ["qa", "qá"],
    "rồi": ["r", "roi"], "luôn": ["lun", "luon"], "mình": ["mik", "mk"], "chán": ["chan"],
}
DRY_RUN_SAMPLES = [
    "Giảng viên giảng bài rất dễ hiểu, không bị chán.", "Sinh viên đăng ký môn học trước khi học kỳ mới bắt đầu.",
    "Bài giảng bình thường, không có gì đặc biệt với mọi người.", "Thầy nhiệt tình lắm nhưng bài tập được giao hơi nhiều.",
]


def _build_teencode_mapping(use_json_dicts: bool = False) -> Tuple[Dict[str, List[str]], re.Pattern]:
    mapping = {k: list(v) for k, v in STANDARD_TO_TEENCODE_DEFAULT.items()}
    if use_json_dicts:
        mapping.update({k: list(v) for k, v in STANDARD_TO_TEENCODE_EXTENDED.items()})
    phrases = sorted(mapping, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(p) for p in phrases) + r")(?!\w)", re.IGNORECASE)
    return mapping, pattern


def inject_teencode(
    text: str, rng: random.Random, rate: float = 1.0, use_json_dicts: bool = False,
    _compiled: Optional[Tuple[Dict[str, List[str]], re.Pattern]] = None,
) -> Tuple[str, int]:
    """Thay thế các cụm từ chuẩn trong câu sang teencode một cách tất định."""
    if not isinstance(text, str) or not text.strip():
        return "", 0
    mapping, pattern = _compiled if _compiled is not None else _build_teencode_mapping(use_json_dicts)
    n_rep = 0

    def _replace(m: re.Match) -> str:
        nonlocal n_rep
        cands = mapping.get(m.group(1).lower())
        if not cands or (rate < 1.0 and rng.random() > rate):
            return m.group(0)
        n_rep += 1
        return rng.choice(cands)

    return pattern.sub(_replace, text), n_rep


def build_teencode_dataset(
    raw_texts: Sequence[str], seed: int = 42, rate: float = 1.0, use_json_dicts: bool = False
) -> Tuple[List[str], List[int]]:
    """Sinh bản teencode song song cho danh sách câu gốc và đếm số lần thay thế."""
    rng, compiled = random.Random(seed), _build_teencode_mapping(use_json_dicts)
    pairs = [inject_teencode(str(t) if t is not None else "", rng, rate, use_json_dicts, compiled) for t in raw_texts]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def make_clean_fn(
    text_col: str = "clean_word_nopunct", normalize_teencode: bool = True, use_json_dicts: bool = False
) -> Callable[[str], str]:
    """Tạo hàm tiền xử lý khớp từng loại cột đầu vào của mô hình."""
    cleaner = VietnameseTextCleaner(
        lowercase="keep_punct" not in text_col, keep_punctuation="keep_punct" in text_col,
        use_word_segmentation="syllable" not in text_col,
        normalize_teencode=normalize_teencode, use_json_dicts=use_json_dicts,
    )
    remove_accents = "no_accent" in text_col
    return lambda t: cleaner.clean(str(t) if t is not None else "", remove_accents=remove_accents)


def _batched_probs(fn: Callable[[List[str]], np.ndarray], texts: List[str], batch_size: int) -> np.ndarray:
    chunks = [fn(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
    return np.vstack(chunks) if chunks else np.empty((0, 3), dtype=float)


def _save_outputs(log_dir: str, prefix: str, payload: Dict[str, Any], df: pd.DataFrame) -> None:
    out = Path(log_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}_metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    df.to_csv(out / f"{prefix}_preds.csv", index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu: {out.as_posix()}/{prefix}_{{metrics.json,preds.csv}}")


def _load_phobert_from_hub(hub_repo: str, device: Any) -> Tuple[Any, Any, Dict[str, Any]]:
    """Tải PhoBERT từ HuggingFace Hub (safetensors + heads.json)."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    class _HubPhoBERT(nn.Module):
        def __init__(self, config: Any, n_out: int, dropout: float = 0.1):
            super().__init__()
            self.encoder, self.dropout, self.head = AutoModel.from_config(config), nn.Dropout(dropout), nn.Linear(config.hidden_size, n_out)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.head(self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]))

    hub_dir = Path(snapshot_download(repo_id=hub_repo))
    heads = json.loads((hub_dir / "heads.json").read_text(encoding="utf-8"))
    if "sentiment" not in heads or not (hub_dir / "sentiment.safetensors").exists():
        raise FileNotFoundError(f"Repo '{hub_repo}' không chứa trọng số sentiment.safetensors.")
    scfg = dict(heads["sentiment"])
    model = _HubPhoBERT(AutoConfig.from_pretrained(hub_dir), int(scfg.get("n_outputs", 3)), float(scfg.get("dropout", 0.1)))
    model.load_state_dict(load_file(str(hub_dir / "sentiment.safetensors"), device="cpu"), strict=True)
    return model.to(device).eval(), AutoTokenizer.from_pretrained(hub_dir), scfg


def load_models(args: argparse.Namespace) -> Dict[str, Any]:
    """Nạp các mô hình có sẵn; thiếu checkpoint nào sẽ cảnh báo và bỏ qua."""
    from src.models.baseline_lr import BaselineTFIDFLogisticRegression
    from src.models.bilstm import load_for_inference as load_bilstm
    from src.models.phobert import get_device, load_for_inference as load_phobert

    device, models, sources = get_device(), {}, {}
    lr_path, bilstm_path, phobert_path = Path(args.lr_ckpt), Path(args.bilstm_ckpt), Path(args.phobert_ckpt)
    vocab_path = bilstm_path.with_suffix(".vocab.json")
    if lr_path.exists():
        models["lr"], sources["lr"] = BaselineTFIDFLogisticRegression().load(str(lr_path)), lr_path.as_posix()
    else:
        print(f"[Cảnh báo] Bỏ qua TF-IDF + LR: thiếu '{lr_path.as_posix()}'.")
    if bilstm_path.exists() and vocab_path.exists():
        models["bilstm"], sources["bilstm"] = load_bilstm(str(bilstm_path), device), bilstm_path.as_posix()
    else:
        print(f"[Cảnh báo] Bỏ qua BiLSTM: thiếu '{bilstm_path.as_posix()}' hoặc .vocab.json.")
    if phobert_path.exists():
        models["phobert"], sources["phobert"] = load_phobert(str(phobert_path), device), phobert_path.as_posix()
    elif args.hub_repo:
        try:
            models["phobert"], sources["phobert"] = _load_phobert_from_hub(args.hub_repo, device), f"hf://{args.hub_repo}"
        except Exception as exc:
            print(f"[Cảnh báo] Bỏ qua PhoBERT: lỗi tải Hub '{args.hub_repo}' ({exc}).")
    if not models:
        raise RuntimeError("Không nạp được mô hình nào. Hãy huấn luyện trước hoặc cung cấp checkpoint.")
    return {"device": device, "models": models, "sources": sources}


def predict_model_probs(
    model_key: str, model_pack: Any, raw_texts: Sequence[str], device: Any,
    normalize_teencode: bool, use_json_dicts: bool, batch_size: int = 64,
) -> Tuple[np.ndarray, List[str]]:
    """Tiền xử lý theo đúng chuẩn của từng mô hình và suy luận theo batch."""
    if model_key not in ("lr", "bilstm", "phobert"):
        raise ValueError(f"Mô hình không hỗ trợ: {model_key}")
    text_col = "clean_word_keep_punct" if model_key == "phobert" else (
        model_pack[2].get("text_col", "clean_word_nopunct") if model_key == "bilstm" else "clean_word_nopunct"
    )
    clean_fn = make_clean_fn(text_col, normalize_teencode, use_json_dicts)
    cleaned = [clean_fn(t) for t in raw_texts]
    if model_key == "lr":
        raw_probs = np.asarray(model_pack.predict_proba(cleaned), dtype=float)
        classes = [int(c) for c in model_pack.classifier.classes_]
        if classes == [0, 1, 2]:
            return raw_probs, cleaned
        aligned = np.zeros((len(cleaned), 3), dtype=float)
        for j, c in enumerate(classes):
            if c in (0, 1, 2):
                aligned[:, c] = raw_probs[:, j]
        return aligned, cleaned

    if model_key == "bilstm":
        from src.models.bilstm import predict_texts as pred_fn
        default_len = 100
    else:
        from src.models.phobert import predict_texts as pred_fn
        default_len = 128
    m, aux, cfg = model_pack
    max_len = int(cfg.get("max_length", default_len))
    return _batched_probs(lambda b: pred_fn(m, aux, b, device, max_length=max_len), cleaned, batch_size), cleaned


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    metrics = compute_metrics(y_true, y_pred)
    per = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {**metrics, "f1_neg": float(per[0]), "f1_neu": float(per[1]), "f1_pos": float(per[2])}


def run_dry_run_teencode(args: argparse.Namespace) -> None:
    """Kiểm tra biến đổi teencode -> hồi phục bằng cleaner mà không nạp mô hình."""
    clean_on, clean_off = make_clean_fn("clean_word_nopunct", True, args.use_json_dicts), make_clean_fn("clean_word_nopunct", False, args.use_json_dicts)
    test_path = Path(args.test_csv)
    raw_texts = pd.read_csv(test_path)["raw_text"].fillna("").astype(str).tolist() if test_path.exists() else list(DRY_RUN_SAMPLES)
    src_desc = f"{test_path.as_posix()} ({len(raw_texts)} câu)" if test_path.exists() else f"mẫu minh họa ({len(raw_texts)} câu)"
    teen_texts, counts = build_teencode_dataset(raw_texts, args.seed, args.teencode_rate, args.use_json_dicts)
    affected = [i for i, c in enumerate(counts) if c > 0]
    print(f"=== Dry-run Teencode | Nguồn: {src_desc} ===")
    print(f"Câu bị biến đổi: {len(affected)}/{len(raw_texts)} ({len(affected) / max(len(raw_texts), 1) * 100:.1f}%) | Tổng thay thế: {sum(counts)}")
    for idx in (affected[:5] or list(range(min(5, len(raw_texts))))):
        print(f"\n[Mẫu #{idx} | thay thế={counts[idx]}]\n  Gốc: {raw_texts[idx]}\n  Teencode: {teen_texts[idx]}"
              f"\n  Clean(F): {clean_off(teen_texts[idx])}\n  Clean(T): {clean_on(teen_texts[idx])}")


def run_teencode_stress_test(bundle: Dict[str, Any], args: argparse.Namespace) -> None:
    """Đánh giá ảnh hưởng của teencode và bộ chuẩn hóa teencode trên tập Test."""
    test_path = Path(args.test_csv)
    if not test_path.exists():
        raise FileNotFoundError(f"Không tìm thấy '{test_path.as_posix()}'. Hãy chạy `python data/prepare_dataset.py` trước.")

    df = pd.read_csv(test_path)
    raw_texts, labels = df["raw_text"].fillna("").astype(str).tolist(), df["label"].astype(int).to_numpy()
    teen_texts, rep_counts = build_teencode_dataset(raw_texts, args.seed, args.teencode_rate, args.use_json_dicts)
    affected = np.array([c > 0 for c in rep_counts], dtype=bool)
    n_aff = int(affected.sum())
    print(f"\n=== Synthetic Teencode Stress-test ({len(df)} câu | bị biến đổi: {n_aff} [{n_aff / len(df) * 100:.1f}%]) ===")

    conditions = [("orig_clean", raw_texts, True), ("teencode_no_norm", teen_texts, False), ("teencode_with_norm", teen_texts, True)]
    preds_df = pd.DataFrame({"raw_text": raw_texts, "teencode_text": teen_texts, "n_replacements": rep_counts, "is_affected": affected, "true_label": labels})
    payload: Dict[str, Any] = {"meta": {
        "test_csv": test_path.as_posix(), "n_total": len(df), "n_affected": n_aff, "total_replacements": int(sum(rep_counts)),
        "seed": args.seed, "teencode_rate": args.teencode_rate, "use_json_dicts": args.use_json_dicts, "sources": bundle["sources"],
    }, "results": {}}
    rows: List[Dict[str, Any]] = []
    for m_key, m_pack in bundle["models"].items():
        payload["results"][m_key] = {"all": {}, "affected": {}}
        for c_name, texts_in, norm_flag in conditions:
            probs, _ = predict_model_probs(m_key, m_pack, texts_in, bundle["device"], norm_flag, args.use_json_dicts, args.batch_size)
            preds = probs.argmax(axis=1)
            preds_df[f"{m_key}_{c_name}_pred"], preds_df[f"{m_key}_{c_name}_conf"] = preds, probs.max(axis=1)
            payload["results"][m_key]["all"][c_name] = evaluate_predictions(labels, preds)
            payload["results"][m_key]["affected"][c_name] = evaluate_predictions(labels[affected], preds[affected]) if n_aff else {}
        for sub_name in ("all", "affected"):
            sub = payload["results"][m_key][sub_name]
            if not sub.get("orig_clean"):
                continue
            f1_o, f1_n, f1_w = sub["orig_clean"]["macro_f1"], sub["teencode_no_norm"]["macro_f1"], sub["teencode_with_norm"]["macro_f1"]
            sub["delta"] = {"drop_f1": f1_n - f1_o, "recovery_f1": f1_w - f1_n}
            rows.append({"model": m_key, "subset": sub_name, "orig_F1": round(f1_o * 100, 2), "no_norm_F1": round(f1_n * 100, 2),
                         "with_norm_F1": round(f1_w * 100, 2), "drop_F1": f"{(f1_n - f1_o) * 100:+.2f}", "recovery_F1": f"{(f1_w - f1_n) * 100:+.2f}"})

    print("\nBảng tóm tắt Synthetic Teencode Stress-test (Macro-F1 %):\n" + pd.DataFrame(rows).to_string(index=False))
    _save_outputs(args.log_dir, "teencode_stress_test", payload, preds_df)


def run_sarcasm_stress_test(bundle: Dict[str, Any], args: argparse.Namespace) -> None:
    """Đánh giá khả năng nhận diện câu mỉa mai miền đại học của các mô hình."""
    sarcasm_path = Path(args.sarcasm_csv)
    if not sarcasm_path.exists():
        raise FileNotFoundError(f"Không tìm thấy bộ câu mỉa mai '{sarcasm_path.as_posix()}'.")

    df = pd.read_csv(sarcasm_path)
    raw_texts, labels = df["raw_text"].fillna("").astype(str).tolist(), df["label"].astype(int).to_numpy()
    is_sarc = df["category"].astype(str).str.startswith("sarcasm_").to_numpy()
    print(f"\n=== Sarcasm Stress-test ({len(df)} câu: {int(is_sarc.sum())} mỉa mai + {int((~is_sarc).sum())} đối chứng) ===")

    out_df = df.assign(true_name=[LABEL_NAMES[int(y)] for y in labels])
    disp_cols, agg_rows = ["id", "category", "true_name"], []
    payload: Dict[str, Any] = {"meta": {"sarcasm_csv": sarcasm_path.as_posix(), "n_total": len(df),
                                        "n_sarcasm": int(is_sarc.sum()), "n_control": int((~is_sarc).sum()), "sources": bundle["sources"]}, "models": {}}
    for m_key, m_pack in bundle["models"].items():
        probs, _ = predict_model_probs(m_key, m_pack, raw_texts, bundle["device"], True, args.use_json_dicts, args.batch_size)
        preds, confs = probs.argmax(axis=1), probs.max(axis=1)
        out_df[f"{m_key}_pred"], out_df[f"{m_key}_pred_name"] = preds, [LABEL_NAMES[int(p)] for p in preds]
        out_df[f"{m_key}_conf"], out_df[f"{m_key}_correct"] = np.round(confs, 4), preds == labels
        out_df[f"{m_key}_view"] = [f"{LABEL_NAMES[int(p)]} ({c * 100:.0f}%)" for p, c in zip(preds, confs)]
        disp_cols.append(f"{m_key}_view")
        correct = preds == labels
        acc_all, acc_sarc, acc_ctrl = float(correct.mean()), float(correct[is_sarc].mean()) if is_sarc.any() else 0.0, float(correct[~is_sarc].mean()) if (~is_sarc).any() else 0.0
        payload["models"][m_key] = {"acc_all": acc_all, "acc_sarcasm_only": acc_sarc, "acc_control": acc_ctrl,
                                     "correct_sarcasm": int(correct[is_sarc].sum()), "correct_control": int(correct[~is_sarc].sum())}
        agg_rows.append({"model": m_key, "acc_sarcasm_only (%)": round(acc_sarc * 100, 1), "acc_control (%)": round(acc_ctrl * 100, 1), "acc_all (%)": round(acc_all * 100, 1)})

    print("\nChi tiết dự đoán từng câu:\n" + out_df[disp_cols].to_string(index=False))
    print("\nTổng hợp Accuracy trên Sarcasm Stress-test:\n" + pd.DataFrame(agg_rows).to_string(index=False))
    _save_outputs(args.log_dir, "sarcasm_stress_test", payload, out_df.drop(columns=[f"{m}_view" for m in bundle["models"]]))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stress-test Teencode & Sarcasm cho 3 mô hình.")
    p.add_argument("--mode", choices=["teencode", "sarcasm", "all"], default="all")
    p.add_argument("--dry-run-teencode", action="store_true", help="Chỉ in mẫu biến đổi teencode, không nạp model.")
    p.add_argument("--use-json-dicts", action="store_true", help="Bật thêm từ điển data/teencode_dict.json.")
    for flag, default in [
        ("--test-csv", "data/processed/test.csv"), ("--sarcasm-csv", "data/sarcasm_stress_test.csv"),
        ("--log-dir", "logs"), ("--lr-ckpt", "models/checkpoints/baseline_tfidf_word.pkl"),
        ("--bilstm-ckpt", "models/checkpoints/bilstm.pt"), ("--phobert-ckpt", "models/checkpoints/phobert.pt"),
    ]:
        p.add_argument(flag, default=default)
    p.add_argument("--hub-repo", default="HQH56/phobert-base-v2-vsfc", help="Truyền '' để tắt fallback Hub.")
    for flag, typ, val in [("--seed", int, 42), ("--teencode-rate", float, 1.0), ("--batch-size", int, 64)]:
        p.add_argument(flag, type=typ, default=val)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.dry_run_teencode:
        return run_dry_run_teencode(args)
    bundle = load_models(args)
    if args.mode in ("teencode", "all"):
        run_teencode_stress_test(bundle, args)
    if args.mode in ("sarcasm", "all"):
        run_sarcasm_stress_test(bundle, args)


if __name__ == "__main__":
    main()
