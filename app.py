"""Demo Gradio: so sánh song song 3 mô hình (TF-IDF + LR, BiLSTM, PhoBERT) và ABSA.

    python app.py
    python app.py --ckpt models/checkpoints/phobert.pt --bilstm-ckpt models/checkpoints/bilstm.pt --absa-ckpt models/checkpoints/absa.pt --share
    python app.py --hub-repo ""   # chỉ dùng checkpoint local, không tải từ HuggingFace Hub

Nếu máy local chưa có phobert.pt / absa.pt, app tự tải từ repo công khai
`HQH56/phobert-base-v2-vsfc` trên HuggingFace Hub (không cần đăng nhập repo gated).
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import torch
from torch import nn

from src.models.absa_model import predict_aspects
from src.models.baseline_lr import BaselineTFIDFLogisticRegression
from src.models.bilstm import (
    load_for_inference as load_bilstm_for_inference,
    predict_texts as predict_bilstm_texts,
)
from src.models.phobert import (
    get_device,
    load_for_inference as load_phobert_for_inference,
    predict_texts as predict_phobert_texts,
)
from src.preprocessing.cleaner import VietnameseTextCleaner, clean_word_keep_punct
from src.utils.sentiment_utils import ASPECT_STATES

VI_LABELS = ["Tiêu cực", "Trung tính", "Tích cực"]
VI_STATES = {"None": "", "Negative": "Tiêu cực", "Neutral": "Trung tính", "Positive": "Tích cực"}
VI_TOPICS = {
    "lecturer": "Giảng viên",
    "program": "Chương trình đào tạo",
    "facility": "Cơ sở vật chất",
    "others": "Khác",
    "SCREEN": "Màn hình",
    "CAMERA": "Camera",
    "FEATURES": "Tính năng",
    "BATTERY": "Pin",
    "PERFORMANCE": "Hiệu năng",
    "STORAGE": "Bộ nhớ",
    "DESIGN": "Thiết kế",
    "PRICE": "Giá cả",
    "GENERAL": "Tổng quan",
    "SER&ACC": "Dịch vụ & Phụ kiện",
}
EXAMPLES = [
    "Giảng viên dạy rất dễ hiểu và nhiệt tình.",
    "Phòng học nóng quá, quạt thì hỏng hết.",
    "Bài giảng bình thường, không có gì đặc biệt.",
    "Thầy dạy hay nhưng bài tập nhiều quá.",
    "Hay thật đấy, đăng ký môn mà web sập cả ngày.",
    "thay day rat de hieu nhung bai tap hoi nhieu",
    "Thầy giảng bài ok lắm mn, ko bị chán :)",
    "Cô dạy rất nhiệt tình và dễ hiểu, nhưng phòng học quá nóng và quạt bị hỏng.",
    "Giảng viên tận tâm, còn giáo trình hơi khó hiểu và bài tập nhiều quá.",
]
ABSA_EXAMPLES = [
    "Cô dạy rất nhiệt tình và dễ hiểu, nhưng phòng học quá nóng và quạt bị hỏng.",
    "Giảng viên tận tâm, còn giáo trình hơi khó hiểu và bài tập nhiều quá.",
    "Giảng viên dạy rất dễ hiểu và nhiệt tình.",
    "Phòng học nóng quá, quạt thì hỏng hết.",
]
VISFD_EXAMPLES = [
    "Pin trâu, chụp ảnh đẹp, màn hình sắc nét nhưng giá hơi cao và máy chơi game hơi nóng.",
    "Thiết kế đẹp, bộ nhớ rộng, nhân viên tư vấn nhiệt tình, mỗi tội pin tụt hơi nhanh.",
    "Màn hình mượt, hiệu năng ổn trong tầm giá, loa nghe hơi nhỏ.",
]


class _HubPhoBERT(nn.Module):
    """Dựng lại kiến trúc PhoBERT / PhoBERTABSA từ HuggingFace Hub export (safetensors + heads.json)."""

    def __init__(self, config, n_outputs: int, dropout: float = 0.1, reshape_shape: Optional[Tuple[int, ...]] = None):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_config(config)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(config.hidden_size, n_outputs)
        self.reshape_shape = reshape_shape

    def forward(self, input_ids, attention_mask):
        feat = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        logits = self.head(self.dropout(feat))
        if self.reshape_shape is not None:
            logits = logits.view(-1, *self.reshape_shape)
        return logits


def _build_cleaner_for_col(text_col: str, default_nopunct: VietnameseTextCleaner):
    """Trả về hàm clean(text) khớp với cột tiền xử lý lúc huấn luyện BiLSTM."""
    remove_accents = "no_accent" in text_col
    if "syllable" in text_col:
        c = VietnameseTextCleaner(lowercase=True, keep_punctuation=False, use_word_segmentation=False)
        return lambda t: c.clean(t, remove_accents=remove_accents)
    if "keep_punct" in text_col:
        c = VietnameseTextCleaner(lowercase=False, keep_punctuation=True, use_word_segmentation=True)
        return lambda t: c.clean(t, remove_accents=remove_accents)
    return lambda t: default_nopunct.clean(t, remove_accents=remove_accents)


def _load_from_hub(hub_repo: str, device: torch.device, need_phobert: bool, need_absa: bool) -> Dict[str, Any]:
    """Tải và dựng PhoBERT / ABSA từ repo HuggingFace Hub công khai."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer

    hub_dir = Path(snapshot_download(repo_id=hub_repo))
    heads = json.loads((hub_dir / "heads.json").read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(hub_dir)
    tok = AutoTokenizer.from_pretrained(hub_dir)

    loaded: Dict[str, Any] = {}
    if need_phobert and (hub_dir / "sentiment.safetensors").exists() and "sentiment" in heads:
        scfg = dict(heads["sentiment"])
        model = _HubPhoBERT(
            config=config,
            n_outputs=int(scfg.get("n_outputs", 3)),
            dropout=float(scfg.get("dropout", 0.1)),
        )
        state = load_file(str(hub_dir / "sentiment.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        loaded["phobert"] = (model, tok, scfg)

    if need_absa and (hub_dir / "absa.safetensors").exists() and "absa" in heads:
        acfg = dict(heads["absa"])
        aspects = list(acfg["aspects"])
        n_states = int(acfg.get("n_states", 4))
        a_model = _HubPhoBERT(
            config=config,
            n_outputs=int(acfg.get("n_outputs", len(aspects) * n_states)),
            dropout=float(acfg.get("dropout", 0.1)),
            reshape_shape=(len(aspects), n_states),
        )
        state = load_file(str(hub_dir / "absa.safetensors"), device="cpu")
        a_model.load_state_dict(state, strict=True)
        a_model.to(device).eval()
        loaded["absa"] = (a_model, tok, acfg)

    return loaded


def load_models(args: argparse.Namespace) -> Dict[str, Any]:
    """Nạp toàn bộ các mô hình hiện có (local trước, thiếu PhoBERT/ABSA thì fallback Hub)."""
    device = get_device()
    cleaner_nopunct = VietnameseTextCleaner(lowercase=True, keep_punctuation=False, use_word_segmentation=True)

    bundle: Dict[str, Any] = {
        "device": device,
        "cleaner_nopunct": cleaner_nopunct,
        "lr": None,
        "bilstm": None,
        "phobert": None,
        "absa": None,
        "status": {},
    }

    # 1. TF-IDF + Logistic Regression
    lr_path = Path(args.lr_ckpt)
    if lr_path.exists():
        lr_model = BaselineTFIDFLogisticRegression().load(str(lr_path))
        bundle["lr"] = lr_model
        bundle["status"]["lr"] = f"Local (`{lr_path.as_posix()}`)"
    else:
        bundle["status"]["lr"] = f"Chưa có checkpoint (`{lr_path.as_posix()}`)"

    # 2. BiLSTM
    bilstm_path = Path(args.bilstm_ckpt)
    vocab_path = bilstm_path.with_suffix(".vocab.json")
    if bilstm_path.exists() and vocab_path.exists():
        b_model, b_vocab, b_cfg = load_bilstm_for_inference(str(bilstm_path), device)
        b_col = b_cfg.get("text_col", "clean_word_nopunct")
        bundle["bilstm"] = (b_model, b_vocab, b_cfg, _build_cleaner_for_col(b_col, cleaner_nopunct))
        bundle["status"]["bilstm"] = f"Local (`{bilstm_path.as_posix()}`, `{b_col}`)"
    else:
        bundle["status"]["bilstm"] = (
            f"Chưa có checkpoint (`{bilstm_path.as_posix()}` — cần thêm file `.vocab.json` đi kèm)"
        )

    # 3. PhoBERT & ABSA (ưu tiên local .pt)
    phobert_path = Path(args.ckpt)
    if phobert_path.exists():
        bundle["phobert"] = load_phobert_for_inference(str(phobert_path), device)
        bundle["status"]["phobert"] = f"Local (`{phobert_path.as_posix()}`)"

    absa_path = Path(args.absa_ckpt)
    mt_path = Path("models/checkpoints/absa_multitask.pt")
    if args.absa_ckpt == "models/checkpoints/absa.pt" and mt_path.exists():
        absa_path = mt_path
    if absa_path.exists():
        from src.models.absa_model import load_absa_for_inference

        a_pack = load_absa_for_inference(str(absa_path), device)
        bundle["absa"] = a_pack
        arch_tag = "Multi-Task v2" if a_pack[2].get("arch", "cls") == "multitask" else "v1"
        bundle["status"]["absa"] = f"Local {arch_tag} (`{absa_path.as_posix()}`)"

    # 4. Fallback HuggingFace Hub nếu thiếu PhoBERT hoặc ABSA local
    need_phobert = bundle["phobert"] is None
    need_absa = bundle["absa"] is None
    if (need_phobert or need_absa) and args.hub_repo:
        try:
            hub_loaded = _load_from_hub(args.hub_repo, device, need_phobert=need_phobert, need_absa=need_absa)
            if "phobert" in hub_loaded:
                bundle["phobert"] = hub_loaded["phobert"]
                bundle["status"]["phobert"] = f"HuggingFace Hub (`{args.hub_repo}`)"
            if "absa" in hub_loaded:
                bundle["absa"] = hub_loaded["absa"]
                bundle["status"]["absa"] = f"HuggingFace Hub (`{args.hub_repo}`)"
        except Exception as e:
            print(f"⚠️ Không thể tải checkpoint từ Hub '{args.hub_repo}': {e}")

    bundle["status"].setdefault("phobert", f"Chưa có checkpoint (`{phobert_path.as_posix()}`)")
    bundle["status"].setdefault("absa", f"Chưa có checkpoint (`{absa_path.as_posix()}`)")

    if not any(bundle[k] is not None for k in ("lr", "bilstm", "phobert")):
        raise RuntimeError(
            "Không nạp được bất kỳ mô hình phân loại nào. "
            "Hãy chạy baseline_lr.py hoặc cung cấp checkpoint / kết nối HuggingFace Hub."
        )

    return bundle


def _probs_to_label_dict(probs) -> Dict[str, float]:
    return {VI_LABELS[i]: float(probs[i]) for i in range(3)}


def _probs_to_row(model_title: str, probs) -> List[Any]:
    if probs is None:
        return [model_title, "Chưa có checkpoint", "–", "–", "–", "–"]
    pred_idx = int(max(range(3), key=lambda i: float(probs[i])))
    return [
        model_title,
        VI_LABELS[pred_idx],
        f"{float(probs[0]) * 100:.1f}%",
        f"{float(probs[1]) * 100:.1f}%",
        f"{float(probs[2]) * 100:.1f}%",
        f"{float(probs[pred_idx]) * 100:.1f}%",
    ]


def build_demo(bundle: Dict[str, Any]) -> gr.Blocks:
    """Tạo giao diện Gradio so sánh 3 mô hình + Tab ABSA."""
    device = bundle["device"]
    cleaner_nopunct: VietnameseTextCleaner = bundle["cleaner_nopunct"]
    lr_model = bundle["lr"]
    bilstm_pack = bundle["bilstm"]
    phobert_pack = bundle["phobert"]
    absa_pack = bundle["absa"]
    status = bundle["status"]

    bilstm_title = "BiLSTM + PhoW2V" if bilstm_pack is not None else "BiLSTM + PhoW2V (Chưa có checkpoint)"
    lr_title = "TF-IDF + Logistic Regression" if lr_model is not None else "TF-IDF + LR (Chưa có checkpoint)"
    phobert_title = "PhoBERT-base-v2" if phobert_pack is not None else "PhoBERT-base-v2 (Chưa có checkpoint)"

    def classify_all(text: str):
        if not text or not text.strip():
            return {}, {}, {}, [], ""

        clean_nopunct = cleaner_nopunct.clean(text)
        clean_keep = clean_word_keep_punct(text)

        # 1. TF-IDF + Logistic Regression
        probs_lr = None
        if lr_model is not None:
            raw_probs = lr_model.predict_proba([clean_nopunct])[0]
            class_map = {int(c): float(p) for c, p in zip(lr_model.classifier.classes_, raw_probs)}
            probs_lr = [class_map.get(i, 0.0) for i in range(3)]

        # 2. BiLSTM
        probs_bilstm = None
        clean_bilstm = clean_nopunct
        if bilstm_pack is not None:
            b_model, b_vocab, b_cfg, b_cleaner = bilstm_pack
            clean_bilstm = b_cleaner(text)
            probs_bilstm = predict_bilstm_texts(
                b_model, b_vocab, [clean_bilstm], device, int(b_cfg.get("max_length", 100))
            )[0]

        # 3. PhoBERT
        probs_phobert = None
        if phobert_pack is not None:
            p_model, p_tok, p_cfg = phobert_pack
            probs_phobert = predict_phobert_texts(
                p_model, p_tok, [clean_keep], device, int(p_cfg.get("max_length", 128))
            )[0]

        table_rows = [
            _probs_to_row("TF-IDF + Logistic Regression", probs_lr),
            _probs_to_row("BiLSTM + PhoW2V", probs_bilstm),
            _probs_to_row("PhoBERT-base-v2", probs_phobert),
        ]

        preproc_info = (
            f"**Tiền xử lý đầu vào:**\n"
            f"- `clean_word_nopunct` *(TF-IDF / BiLSTM)*: `{clean_nopunct or '(rỗng)'}`\n"
            f"- `clean_word_keep_punct` *(PhoBERT / ABSA)*: `{clean_keep or '(rỗng)'}`"
        )
        if bilstm_pack is not None and clean_bilstm != clean_nopunct:
            preproc_info += f"\n- `BiLSTM input`: `{clean_bilstm or '(rỗng)'}`"

        return (
            _probs_to_label_dict(probs_lr) if probs_lr is not None else {},
            _probs_to_label_dict(probs_bilstm) if probs_bilstm is not None else {},
            _probs_to_label_dict(probs_phobert) if probs_phobert is not None else {},
            table_rows,
            preproc_info,
        )

    def analyze_aspects(text: str):
        if absa_pack is None or not text or not text.strip():
            return [], ""
        a_model, a_tok, a_cfg = absa_pack
        pred, probs, details = predict_aspects(
            a_model, a_tok, a_cfg, [clean_word_keep_punct(text)], device, return_details=True
        )
        kw_batch = details.get("keywords")
        rows = []
        for j, (asp, s) in enumerate(zip(a_cfg["aspects"], pred[0])):
            if int(s) > 0:
                kw_str = "–"
                if kw_batch and kw_batch[0] and j < len(kw_batch[0]) and kw_batch[0][j]:
                    kw_str = ", ".join(f"{w} ({wt:.2f})" for w, wt in kw_batch[0][j])
                rows.append([
                    VI_TOPICS.get(asp, asp),
                    VI_STATES[ASPECT_STATES[int(s)]],
                    round(float(probs[0, j, int(s)]), 3),
                    kw_str,
                ])
        n_found = len(rows)
        if not rows:
            rows = [["(không phát hiện khía cạnh nào)", "", "", "–"]]

        summary = f"**Số khía cạnh phát hiện:** {n_found}"
        sent_probs = details.get("sent_probs")
        if sent_probs is not None and a_cfg.get("mode", "vsfc_topic") != "visfd":
            sp = sent_probs[0]
            s_idx = int(sp.argmax())
            summary += f" | **Cảm xúc tổng thể (nhánh phụ trợ):** {VI_LABELS[s_idx]} ({float(sp[s_idx]) * 100:.1f}%)"
        return rows, summary

    status_md = (
        "# Phân tích cảm xúc văn bản tiếng Việt — Nhóm 18\n"
        f"**Thiết bị suy luận:** `{device}` | "
        f"**TF-IDF + LR:** {status['lr']} | "
        f"**BiLSTM:** {status['bilstm']} | "
        f"**PhoBERT:** {status['phobert']} | "
        f"**ABSA:** {status['absa']}"
    )

    with gr.Blocks(title="Phân tích cảm xúc tiếng Việt - Nhóm 18") as demo:
        gr.Markdown(status_md)

        with gr.Tab("So sánh 3 mô hình (Cảm xúc 3 lớp)"):
            inp = gr.Textbox(label="Nhập câu bình luận tiếng Việt", lines=3, placeholder="Ví dụ: Thầy dạy hay nhưng bài tập nhiều quá.")
            analyze_btn = gr.Button("Phân tích & So sánh", variant="primary")

            with gr.Row():
                with gr.Column():
                    lbl_lr = gr.Label(label=lr_title, num_top_classes=3)
                with gr.Column():
                    lbl_bilstm = gr.Label(label=bilstm_title, num_top_classes=3)
                with gr.Column():
                    lbl_phobert = gr.Label(label=phobert_title, num_top_classes=3)

            compare_table = gr.Dataframe(
                headers=["Mô hình", "Dự đoán", "Tiêu cực", "Trung tính", "Tích cực", "Độ tin cậy"],
                label="Bảng tổng hợp xác suất 3 mô hình",
                interactive=False,
            )
            preproc_md = gr.Markdown()

            outputs = [lbl_lr, lbl_bilstm, lbl_phobert, compare_table, preproc_md]
            analyze_btn.click(fn=classify_all, inputs=inp, outputs=outputs)
            inp.submit(fn=classify_all, inputs=inp, outputs=outputs)
            inp.input(fn=lambda: ({}, {}, {}, [], ""), inputs=None, outputs=outputs)

            gr.Examples(EXAMPLES, inputs=inp)

        if absa_pack is not None:
            with gr.Tab("Theo chủ đề (ABSA)"):
                inp2 = gr.Textbox(label="Nhập phản hồi", lines=3)
                table = gr.Dataframe(
                    headers=["Chủ đề / khía cạnh", "Cảm xúc", "Độ tin cậy", "Từ khóa nổi bật (Attention)"],
                    interactive=False,
                )
                absa_summary_md = gr.Markdown()
                analyze_btn2 = gr.Button("Phân tích khía cạnh", variant="primary")
                absa_outputs = [table, absa_summary_md]
                analyze_btn2.click(fn=analyze_aspects, inputs=inp2, outputs=absa_outputs)
                inp2.submit(fn=analyze_aspects, inputs=inp2, outputs=absa_outputs)
                inp2.input(fn=lambda: ([], ""), inputs=None, outputs=absa_outputs)
                tab_examples = VISFD_EXAMPLES if absa_pack[2].get("mode") == "visfd" else ABSA_EXAMPLES
                gr.Examples(tab_examples, inputs=inp2)

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio Demo so sánh TF-IDF+LR, BiLSTM, PhoBERT và ABSA")
    p.add_argument("--lr-ckpt", default="models/checkpoints/baseline_tfidf_word.pkl")
    p.add_argument("--bilstm-ckpt", default="models/checkpoints/bilstm.pt")
    p.add_argument("--ckpt", default="models/checkpoints/phobert.pt")
    p.add_argument("--absa-ckpt", default="models/checkpoints/absa.pt")
    p.add_argument("--hub-repo", default="HQH56/phobert-base-v2-vsfc",
                   help="Repo HuggingFace công khai để tải PhoBERT/ABSA nếu thiếu file .pt local (đặt '' để tắt)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    bundle = load_models(args)
    demo = build_demo(bundle)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
