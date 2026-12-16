"""Stress-test độ bền mô hình với Teencode tổng hợp và Câu mỉa mai (không cần train lại).

    python stress_test.py --dry-run-teencode
    python stress_test.py --dry-run-teencode --teencode-profile in_dict
    python stress_test.py --mode teencode
    python stress_test.py --mode teencode --teencode-profile extreme
    python stress_test.py --mode sarcasm
    python stress_test.py --mode all --hub-repo ""
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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
# Bộ ánh xạ khắc nghiệt sát mạng xã hội Việt Nam: phủ định, cảm xúc chủ đạo, viết tắt OOV & không dấu cục bộ.
STANDARD_TO_TEENCODE_HARSH: Dict[str, List[str]] = {
    # Phủ định & liên từ đối lập
    "không": ["hok", "hem", "hổng", "hong", "k0", "ko"],
    "chưa": ["chx", "chua", "chưaa"],
    "nhưng": ["nhg", "nhưg", "nhung"],
    # Từ cảm xúc tích cực
    "nhiệt tình": ["nhiet tinh", "ntinh", "nhiệt tìh"],
    "dễ hiểu": ["dễ hỉu", "de hiu", "dể hỉu"],
    "tận tâm": ["tan tam", "tận tậm", "ttâm"],
    "tận tình": ["tan tinh", "tận tìh"],
    "vui vẻ": ["zui zẻ", "vui ve", "zui vẻ"],
    "vui tính": ["zui tính", "vui tinh"],
    "hiệu quả": ["hieu qua", "hiệu qả"],
    "đầy đủ": ["day du", "đày đủ"],
    "thân thiện": ["than thien", "thân thỉện"],
    "rõ ràng": ["ro rang", "rõ ràg"],
    "chu đáo": ["chu dao"],
    "tuyệt vời": ["tuyet voi", "tuyệt zời"],
    "hài lòng": ["hai long", "hài lòg"],
    "hay": ["hayyy", "hayy", "hayz"],
    "tốt": ["tốttt", "tot", "okie", "oke"],
    "thích": ["thik", "thík", "thíchhh"],
    "vui": ["zui", "zuiii"],
    "dễ": ["dể", "de"],
    "giỏi": ["gioi", "giỏiii"],
    "ổn": ["on", "ổnnn"],
    "kỹ": ["ky", "kỹỹ"],
    # Từ cảm xúc tiêu cực & phó từ mức độ
    "khó hiểu": ["kho hiu", "khó hỉu"],
    "nhàm chán": ["nham chan", "nhàm chánn"],
    "buồn ngủ": ["bun ngu", "bn ngủ", "buồn ngủu"],
    "khó": ["kho", "khóoo", "khóo"],
    "chán": ["chan", "chánnn", "chánn"],
    "nhanh": ["nhanhh", "nhah", "nhanhhh"],
    "chậm": ["cham", "chậmmm", "chậmm"],
    "thiếu": ["thieu", "thiu"],
    "kém": ["kem", "kémmm"],
    "tệ": ["te", "tệee"],
    "rất": ["rứt", "rat", "rấttt"],
    "quá": ["qá", "wa", "quáaa", "qa"],
    "nhiều": ["nhìu", "nhiu", "nhìuuu"],
    "hơi": ["hoi", "hơiii"],
    "ít": ["it", "íttt"],
    "hiểu": ["hỉu", "hiu"],
    "bình thường": ["bth", "bthg", "bt"],
    # Từ vựng miền đại học & hư từ (trộn trong và ngoài từ điển)
    "giảng viên": ["gv", "gvien"],
    "giáo viên": ["gv", "gvien"],
    "sinh viên": ["sv", "svien"],
    "học sinh": ["hs"],
    "bài tập": ["btap", "bai tap"],
    "thời gian": ["tgian", "tg"],
    "kiến thức": ["kthuc", "kien thuc"],
    "thực hành": ["thuc hanh", "thực hàh"],
    "lý thuyết": ["ly thuyet", "lthuyet"],
    "phương pháp": ["pphap", "pp"],
    "truyền đạt": ["truyen dat", "truyền đat"],
    "hướng dẫn": ["hdẫn", "huong dan"],
    "nội dung": ["ndung", "nd"],
    "giảng bài": ["giang bai"],
    "mọi người": ["mn", "mng"],
    "đăng ký": ["đk", "dk", "đký"],
    "như thế nào": ["ntn", "nhu nao"],
    "bây giờ": ["bh", "bjo"],
    "cảm ơn": ["tks", "thanks", "cam on"],
    "được": ["đc", "dc", "duoc"],
    "trước": ["trc", "trk"],
    "người": ["ng", "ngừi"],
    "với": ["vs", "voi"],
    "vậy": ["zậy", "z", "vay"],
    "gì": ["j", "zì"],
    "rồi": ["r", "roi", "roài"],
    "luôn": ["lun", "luon", "luônn"],
    "mình": ["mik", "mk", "mìh"],
}
SENTIMENT_PHRASES: Set[str] = {
    "không", "chưa", "nhưng",
    "nhiệt tình", "dễ hiểu", "tận tâm", "tận tình", "vui vẻ", "vui tính",
    "hiệu quả", "đầy đủ", "thân thiện", "rõ ràng", "chu đáo", "tuyệt vời", "hài lòng",
    "hay", "tốt", "thích", "vui", "dễ", "giỏi", "ổn", "kỹ",
    "khó hiểu", "nhàm chán", "buồn ngủ", "khó", "chán", "nhanh", "chậm",
    "thiếu", "kém", "tệ", "rất", "quá", "nhiều", "hơi", "ít", "hiểu", "bình thường",
}
ELONGATABLE_WORDS: Set[str] = {
    "hay", "tốt", "chán", "khó", "dễ", "vui", "buồn", "nhanh", "chậm",
    "kém", "tệ", "giỏi", "ổn", "đẹp", "xấu", "dở", "sợ", "mệt",
    "nặng", "nhẹ", "lâu", "dài", "ngắn", "cũ", "ồn", "nóng", "lạnh",
    "rối", "nhạt", "khô", "cứng", "sai", "đúng", "thiếu", "đủ",
    "quá", "lắm", "rất", "hơi", "ít", "nhiều", "cực", "siêu",
    "đỉnh", "xịn", "thật", "thiệt", "thích", "yêu", "ghét", "chê", "khen",
}
PROFILE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "in_dict": {"elongate_rate": 0.0, "noaccent_rate": 0.0},
    "harsh": {"elongate_rate": 0.35, "noaccent_rate": 0.25},
    "extreme": {"elongate_rate": 0.50, "noaccent_rate": 0.45},
}
DRY_RUN_SAMPLES = [
    "Giảng viên giảng bài rất dễ hiểu, không bị chán.", "Sinh viên đăng ký môn học trước khi học kỳ mới bắt đầu.",
    "Bài giảng bình thường, không có gì đặc biệt với mọi người.", "Thầy nhiệt tình lắm nhưng bài tập được giao hơi nhiều.",
]


def _strip_diacritics_word(word: str) -> str:
    nfd = unicodedata.normalize("NFD", word)
    stripped = re.sub(r"[\u0300-\u036f]", "", nfd).replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", stripped)


def _get_active_cleaner_dict(use_json_dicts: bool = True) -> Dict[str, str]:
    return VietnameseTextCleaner(use_json_dicts=use_json_dicts, use_word_segmentation=False).teencode_dict


def _build_teencode_mapping(
    profile: str = "harsh", use_json_dicts: bool = True
) -> Tuple[Dict[str, List[str]], re.Pattern, Dict[str, str]]:
    if profile not in PROFILE_DEFAULTS:
        raise ValueError(f"Profile không hợp lệ: {profile}")
    if profile == "in_dict":
        mapping = {k: list(v) for k, v in STANDARD_TO_TEENCODE_DEFAULT.items()}
        if use_json_dicts:
            mapping.update({k: list(v) for k, v in STANDARD_TO_TEENCODE_EXTENDED.items()})
    else:
        mapping = {k: list(v) for k, v in STANDARD_TO_TEENCODE_HARSH.items()}
    phrases = sorted(mapping, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(p) for p in phrases) + r")(?!\w)", re.IGNORECASE)
    return mapping, pattern, _get_active_cleaner_dict(use_json_dicts)


def _perturb_unmatched_segment(
    seg: str, rng: random.Random, elongate_rate: float, noaccent_rate: float, stats: Dict[str, int]
) -> str:
    if not seg or (elongate_rate <= 0.0 and noaccent_rate <= 0.0):
        return seg
    parts: List[str] = []
    pos = 0
    for m in re.finditer(r"[^\W\d_]+", seg, re.UNICODE):
        parts.append(seg[pos : m.start()])
        tok = m.group(0)
        tok_low = tok.lower()
        new_tok = tok
        if not (tok_low.startswith("colon") or tok_low in {"doubledot", "fraction"}):
            elongated = False
            if elongate_rate > 0.0 and tok_low in ELONGATABLE_WORDS and not re.search(r"(.)\1$", tok):
                if rng.random() < elongate_rate:
                    new_tok = tok + tok[-1] * rng.choice([2, 3])
                    stats["n_elongated"] += 1
                    stats["n_sentiment_rep"] += 1
                    elongated = True
            if not elongated and noaccent_rate > 0.0 and len(tok) >= 3:
                stripped = _strip_diacritics_word(tok)
                if stripped != tok and rng.random() < noaccent_rate:
                    new_tok = stripped
                    stats["n_noaccent"] += 1
        parts.append(new_tok)
        pos = m.end()
    parts.append(seg[pos:])
    return "".join(parts)


def inject_teencode(
    text: str, rng: random.Random, rate: float = 1.0, use_json_dicts: bool = True,
    profile: str = "harsh", elongate_rate: Optional[float] = None, noaccent_rate: Optional[float] = None,
    _compiled: Optional[Tuple[Dict[str, List[str]], re.Pattern, Dict[str, str]]] = None,
) -> Tuple[str, Dict[str, int]]:
    """Biến đổi câu chuẩn sang teencode + nhiễu mạng xã hội (OOV, kéo dài chữ, rớt dấu cục bộ)."""
    empty_stats = {
        "n_replacements": 0, "n_phrase_rep": 0, "n_in_dict_rep": 0, "n_oov_rep": 0,
        "n_sentiment_rep": 0, "n_elongated": 0, "n_noaccent": 0, "n_tokens": 0,
    }
    if not isinstance(text, str) or not text.strip():
        return "", empty_stats
    eff_elong = PROFILE_DEFAULTS[profile]["elongate_rate"] if elongate_rate is None else elongate_rate
    eff_noacc = PROFILE_DEFAULTS[profile]["noaccent_rate"] if noaccent_rate is None else noaccent_rate
    mapping, pattern, active_dict = _compiled if _compiled is not None else _build_teencode_mapping(profile, use_json_dicts)

    stats = dict(empty_stats)
    stats["n_tokens"] = len(re.findall(r"\w+", text, re.UNICODE))
    out_parts: List[str] = []
    pos = 0
    for m in pattern.finditer(text):
        out_parts.append(_perturb_unmatched_segment(text[pos : m.start()], rng, eff_elong, eff_noacc, stats))
        phrase_low = m.group(1).lower()
        cands = mapping.get(phrase_low)
        if not cands or (rate < 1.0 and rng.random() > rate):
            out_parts.append(_perturb_unmatched_segment(m.group(0), rng, eff_elong, eff_noacc, stats))
        else:
            cand = rng.choice(cands)
            out_parts.append(cand)
            stats["n_phrase_rep"] += 1
            if cand.lower() in active_dict:
                stats["n_in_dict_rep"] += 1
            else:
                stats["n_oov_rep"] += 1
            if phrase_low in SENTIMENT_PHRASES:
                stats["n_sentiment_rep"] += 1
        pos = m.end()
    out_parts.append(_perturb_unmatched_segment(text[pos:], rng, eff_elong, eff_noacc, stats))
    stats["n_replacements"] = stats["n_phrase_rep"] + stats["n_elongated"] + stats["n_noaccent"]
    return "".join(out_parts), stats


def build_teencode_dataset(
    raw_texts: Sequence[str], seed: int = 42, rate: float = 1.0, use_json_dicts: bool = True,
    profile: str = "harsh", elongate_rate: Optional[float] = None, noaccent_rate: Optional[float] = None,
) -> Tuple[List[str], List[Dict[str, int]]]:
    """Sinh bản teencode song song cho danh sách câu gốc và trả thống kê nhiễu từng câu."""
    rng = random.Random(seed)
    compiled = _build_teencode_mapping(profile, use_json_dicts)
    pairs = [
        inject_teencode(str(t) if t is not None else "", rng, rate, use_json_dicts, profile, elongate_rate, noaccent_rate, compiled)
        for t in raw_texts
    ]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def make_clean_fn(
    text_col: str = "clean_word_nopunct", normalize_teencode: bool = True, use_json_dicts: bool = True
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

    try:
        hub_dir = Path(snapshot_download(repo_id=hub_repo))
    except Exception:
        hub_dir = Path(snapshot_download(repo_id=hub_repo, local_files_only=True))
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


def _resolve_noise_rates(args: argparse.Namespace) -> Tuple[float, float]:
    d = PROFILE_DEFAULTS[args.teencode_profile]
    return (
        d["elongate_rate"] if args.elongate_rate is None else args.elongate_rate,
        d["noaccent_rate"] if args.noaccent_rate is None else args.noaccent_rate,
    )


def run_dry_run_teencode(args: argparse.Namespace) -> None:
    """Kiểm tra biến đổi teencode -> hồi phục bằng cleaner mà không nạp mô hình."""
    clean_on, clean_off = make_clean_fn("clean_word_nopunct", True, args.use_json_dicts), make_clean_fn("clean_word_nopunct", False, args.use_json_dicts)
    test_path = Path(args.test_csv)
    raw_texts = pd.read_csv(test_path)["raw_text"].fillna("").astype(str).tolist() if test_path.exists() else list(DRY_RUN_SAMPLES)
    src_desc = f"{test_path.as_posix()} ({len(raw_texts)} câu)" if test_path.exists() else f"mẫu minh họa ({len(raw_texts)} câu)"
    eff_elong, eff_noacc = _resolve_noise_rates(args)
    teen_texts, stats_list = build_teencode_dataset(
        raw_texts, args.seed, args.teencode_rate, args.use_json_dicts,
        args.teencode_profile, eff_elong, eff_noacc,
    )
    n_tot = max(len(raw_texts), 1)
    affected = [i for i, s in enumerate(stats_list) if s["n_replacements"] > 0]
    n_sent_aff = sum(1 for s in stats_list if s["n_sentiment_rep"] > 0)
    n_oov_aff = sum(1 for s in stats_list if (s["n_oov_rep"] + s["n_elongated"] + s["n_noaccent"]) > 0)
    tot_rep = sum(s["n_replacements"] for s in stats_list)
    tot_tok = sum(s["n_tokens"] for s in stats_list)
    tot_in = sum(s["n_in_dict_rep"] for s in stats_list)
    tot_oov = sum(s["n_oov_rep"] for s in stats_list)
    tot_el = sum(s["n_elongated"] for s in stats_list)
    tot_na = sum(s["n_noaccent"] for s in stats_list)

    print(f"=== Dry-run Teencode | Profile: {args.teencode_profile} (elong={eff_elong:.2f}, noacc={eff_noacc:.2f}) | Nguồn: {src_desc} ===")
    print(
        f"Câu bị biến đổi: {len(affected)}/{len(raw_texts)} ({len(affected) / n_tot * 100:.1f}%) | "
        f"Đổi từ cảm xúc: {n_sent_aff} ({n_sent_aff / n_tot * 100:.1f}%) | "
        f"Có nhiễu OOV: {n_oov_aff} ({n_oov_aff / n_tot * 100:.1f}%)"
    )
    print(
        f"Tổng nhiễu: {tot_rep} / {tot_tok} token ({tot_rep / max(tot_tok, 1) * 100:.1f}%) | "
        f"Chi tiết: in_dict={tot_in}, oov={tot_oov}, elongated={tot_el}, noaccent={tot_na}"
    )
    sent_idx = [i for i, s in enumerate(stats_list) if s["n_sentiment_rep"] > 0 and s["n_oov_rep"] + s["n_elongated"] + s["n_noaccent"] > 0]
    sample_idx = (sent_idx[:7] if len(sent_idx) >= 7 else affected[:7]) or list(range(min(7, len(raw_texts))))
    for idx in sample_idx:
        s = stats_list[idx]
        print(
            f"\n[Mẫu #{idx} | rep={s['n_replacements']} (in_dict={s['n_in_dict_rep']}, oov={s['n_oov_rep']}, "
            f"elong={s['n_elongated']}, noacc={s['n_noaccent']}, sent={s['n_sentiment_rep']})]"
            f"\n  Gốc     : {raw_texts[idx]}"
            f"\n  Teencode: {teen_texts[idx]}"
            f"\n  Clean(F): {clean_off(teen_texts[idx])}"
            f"\n  Clean(T): {clean_on(teen_texts[idx])}"
        )


def run_teencode_stress_test(bundle: Dict[str, Any], args: argparse.Namespace) -> None:
    """Đánh giá ảnh hưởng của teencode + nhiễu mạng xã hội và bộ chuẩn hóa trên tập Test."""
    test_path = Path(args.test_csv)
    if not test_path.exists():
        raise FileNotFoundError(f"Không tìm thấy '{test_path.as_posix()}'. Hãy chạy `python data/prepare_dataset.py` trước.")

    df = pd.read_csv(test_path)
    raw_texts, labels = df["raw_text"].fillna("").astype(str).tolist(), df["label"].astype(int).to_numpy()
    eff_elong, eff_noacc = _resolve_noise_rates(args)
    teen_texts, stats_list = build_teencode_dataset(
        raw_texts, args.seed, args.teencode_rate, args.use_json_dicts,
        args.teencode_profile, eff_elong, eff_noacc,
    )
    rep_counts = [s["n_replacements"] for s in stats_list]
    affected = np.array([c > 0 for c in rep_counts], dtype=bool)
    sentiment_affected = np.array([s["n_sentiment_rep"] > 0 for s in stats_list], dtype=bool)
    oov_affected = np.array([(s["n_oov_rep"] + s["n_elongated"] + s["n_noaccent"]) > 0 for s in stats_list], dtype=bool)

    n_aff = int(affected.sum())
    n_sent_aff = int(sentiment_affected.sum())
    n_oov_aff = int(oov_affected.sum())
    tot_rep = int(sum(rep_counts))
    tot_phrase = int(sum(s["n_phrase_rep"] for s in stats_list))
    tot_in_dict = int(sum(s["n_in_dict_rep"] for s in stats_list))
    tot_oov = int(sum(s["n_oov_rep"] for s in stats_list))
    tot_elong = int(sum(s["n_elongated"] for s in stats_list))
    tot_noacc = int(sum(s["n_noaccent"] for s in stats_list))
    tot_tokens = int(sum(s["n_tokens"] for s in stats_list))
    tok_pert_rate = tot_rep / max(tot_tokens, 1)

    print(
        f"\n=== Synthetic Teencode Stress-test | Profile: {args.teencode_profile} "
        f"(elong={eff_elong:.2f}, noacc={eff_noacc:.2f}) ==="
    )
    print(
        f"Tổng: {len(df)} câu | Bị biến đổi: {n_aff} ({n_aff / len(df) * 100:.1f}%) | "
        f"Đổi từ cảm xúc: {n_sent_aff} ({n_sent_aff / len(df) * 100:.1f}%) | "
        f"Nhiễu OOV: {n_oov_aff} ({n_oov_aff / len(df) * 100:.1f}%)"
    )
    print(
        f"Tổng lượt biến đổi: {tot_rep} ({tok_pert_rate * 100:.1f}% token) | "
        f"in_dict={tot_in_dict}, oov={tot_oov}, elongated={tot_elong}, noaccent={tot_noacc}"
    )

    conditions = [("orig_clean", raw_texts, True), ("teencode_no_norm", teen_texts, False), ("teencode_with_norm", teen_texts, True)]
    preds_df = pd.DataFrame({
        "raw_text": raw_texts,
        "teencode_text": teen_texts,
        "n_replacements": rep_counts,
        "n_phrase_rep": [s["n_phrase_rep"] for s in stats_list],
        "n_in_dict_rep": [s["n_in_dict_rep"] for s in stats_list],
        "n_oov_rep": [s["n_oov_rep"] for s in stats_list],
        "n_sentiment_rep": [s["n_sentiment_rep"] for s in stats_list],
        "n_elongated": [s["n_elongated"] for s in stats_list],
        "n_noaccent": [s["n_noaccent"] for s in stats_list],
        "is_affected": affected,
        "is_sentiment_affected": sentiment_affected,
        "is_oov_affected": oov_affected,
        "true_label": labels,
    })
    payload: Dict[str, Any] = {"meta": {
        "test_csv": test_path.as_posix(),
        "n_total": len(df),
        "n_affected": n_aff,
        "n_sentiment_affected": n_sent_aff,
        "n_oov_affected": n_oov_aff,
        "total_replacements": tot_rep,
        "total_phrase_replacements": tot_phrase,
        "total_in_dict_replacements": tot_in_dict,
        "total_oov_replacements": tot_oov,
        "total_elongated": tot_elong,
        "total_noaccent": tot_noacc,
        "token_perturbation_rate": tok_pert_rate,
        "profile": args.teencode_profile,
        "elongate_rate": eff_elong,
        "noaccent_rate": eff_noacc,
        "seed": args.seed,
        "teencode_rate": args.teencode_rate,
        "use_json_dicts": args.use_json_dicts,
        "sources": bundle["sources"],
    }, "results": {}}
    subsets = [
        ("all", np.ones(len(df), dtype=bool)),
        ("affected", affected),
        ("sentiment_affected", sentiment_affected),
        ("oov_affected", oov_affected),
    ]
    rows: List[Dict[str, Any]] = []
    for m_key, m_pack in bundle["models"].items():
        payload["results"][m_key] = {name: {} for name, _ in subsets}
        for c_name, texts_in, norm_flag in conditions:
            probs, _ = predict_model_probs(m_key, m_pack, texts_in, bundle["device"], norm_flag, args.use_json_dicts, args.batch_size)
            preds = probs.argmax(axis=1)
            preds_df[f"{m_key}_{c_name}_pred"], preds_df[f"{m_key}_{c_name}_conf"] = preds, probs.max(axis=1)
            for sub_name, mask in subsets:
                payload["results"][m_key][sub_name][c_name] = evaluate_predictions(labels[mask], preds[mask]) if mask.any() else {}
        for sub_name, mask in subsets:
            sub = payload["results"][m_key][sub_name]
            if not sub.get("orig_clean"):
                continue
            f1_o, f1_n, f1_w = sub["orig_clean"]["macro_f1"], sub["teencode_no_norm"]["macro_f1"], sub["teencode_with_norm"]["macro_f1"]
            sub["delta"] = {"drop_f1": f1_n - f1_o, "recovery_f1": f1_w - f1_n, "residual_drop_f1": f1_w - f1_o}
            rows.append({
                "model": m_key,
                "subset": sub_name,
                "n": int(mask.sum()),
                "orig_F1": round(f1_o * 100, 2),
                "no_norm_F1": round(f1_n * 100, 2),
                "with_norm_F1": round(f1_w * 100, 2),
                "drop_F1": f"{(f1_n - f1_o) * 100:+.2f}",
                "recovery_F1": f"{(f1_w - f1_n) * 100:+.2f}",
                "residual_F1": f"{(f1_w - f1_o) * 100:+.2f}",
            })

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
    p.add_argument("--use-json-dicts", action=argparse.BooleanOptionalAction, default=True,
                   help="Bật từ điển ViLexNorm trong data/teencode_dict.json (dùng --no-use-json-dicts để lùi về 35 mục cơ bản).")
    p.add_argument("--teencode-profile", choices=["in_dict", "harsh", "extreme"], default="harsh",
                   help="Mức độ nhiễu teencode: in_dict (15 cụm chuẩn), harsh (sát MXH), extreme (rất nặng).")
    p.add_argument("--elongate-rate", type=float, default=None, help="Tỉ lệ kéo dài ký tự ở từ cảm xúc (mặc định theo profile).")
    p.add_argument("--noaccent-rate", type=float, default=None, help="Tỉ lệ mất dấu cục bộ trên từ thường (mặc định theo profile).")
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
