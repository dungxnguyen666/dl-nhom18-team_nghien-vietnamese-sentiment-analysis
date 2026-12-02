"""Mở rộng: Phân tích cảm xúc theo khía cạnh (ABSA) bằng học đa nhiệm trên PhoBERT (TV3).

Một encoder PhoBERT dùng chung, N nhánh phân loại (mỗi khía cạnh một nhánh), mỗi nhánh dự đoán
4 trạng thái: 0 None, 1 Negative, 2 Neutral, 3 Positive. Loss = trung bình cross-entropy của N nhánh,
mỗi nhánh có class_weights riêng tính trên Train (chặn trên max_class_weight vì lớp None áp đảo).

Hai chế độ dữ liệu (cfg["mode"]):
  vsfc_topic (mặc định): dùng ngay data/processed/*.csv của UIT-VSFC. Khía cạnh = chủ đề của câu
      (lecturer, program, facility, others - lấy từ cột topic/encoded_topic). Mỗi câu có đúng một chủ đề
      nên chủ đề của câu mang nhãn cảm xúc, các chủ đề khác là None -> bài toán (chủ đề, cảm xúc).
      Đây là phiên bản ABSA thu gọn vì VSFC không có khía cạnh đa nhãn như ViSFD.
  visfd: dùng data/processed_absa/*.csv của UIT-ViSFD (tạo bằng data/prepare_absa_dataset.py), mỗi câu
      có thể nhắc nhiều khía cạnh.

Chạy:  python -m src.models.absa_model --wandb
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer

from src.models.phobert import (DEFAULTS, PhoBERTClassifier, build_parser, fit, get_device, init_wandb,
                                load_cfg, load_for_inference, make_loader, predict_probs, predict_texts,
                                run_name)
from src.utils.sentiment_utils import (absa_preds_dataframe, balanced_class_weights, decode_single,
                                       pair_metrics, set_seed, topic_metrics, vsfc_to_aspect_matrix)

# 10 khía cạnh của UIT-ViSFD (chỉ dùng cho mode "visfd"; kiểm tra lại với dữ liệu thật).
ASPECTS_VISFD = ["SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE", "STORAGE", "DESIGN",
                 "PRICE", "GENERAL", "SER&ACC"]

ABSA_DEFAULTS = {**DEFAULTS, "mode": "vsfc_topic", "aspects": None, "n_states": 4,
                 "max_class_weight": 10.0, "monitor": "pair_f1", "visfd_dir": "data/processed_absa"}


class PhoBERTABSA(PhoBERTClassifier):
    """Encoder dùng chung + N đầu phân loại (cài đặt bằng một Linear N*4 rồi tách thành (N, 4))."""

    def __init__(self, model_name, n_aspects, n_states=4, dropout=0.1):
        super().__init__(model_name, n_outputs=n_aspects * n_states, dropout=dropout)
        self.n_aspects, self.n_states = n_aspects, n_states

    def forward(self, input_ids, attention_mask):
        logits = super().forward(input_ids, attention_mask)
        return logits.view(-1, self.n_aspects, self.n_states)


class MultiAspectLoss(nn.Module):
    """Trung bình cross-entropy theo khía cạnh; weights có shape (N, n_states)."""

    def __init__(self, weights):
        super().__init__()
        self.register_buffer("w", weights)

    def forward(self, logits, labels):
        n = logits.size(1)
        return sum(F.cross_entropy(logits[:, j], labels[:, j], weight=self.w[j]) for j in range(n)) / n


def make_absa_eval_fn(device, aspects, single):
    """single=True: mỗi câu đúng một chủ đề -> giải mã bằng decode_single và đo thêm topic/sentiment."""
    def eval_fn(model, loader):
        probs, y = predict_probs(model, loader, device)      # probs: (n, N, 4)
        pred = decode_single(probs) if single else probs.argmax(-1)
        m = pair_metrics(y, pred, aspects)
        if single:
            m.update(topic_metrics(y, pred))
        return m
    return eval_fn


def load_frames(cfg):
    """Trả (train, val, test, aspects, y_train, y_val, y_test) theo cfg['mode']."""
    if cfg["mode"] == "vsfc_topic":
        frames = [pd.read_csv(cfg[k]) for k in ("train_path", "val_path", "test_path")]
        names = frames[0].groupby("encoded_topic")["topic"].first().sort_index()
        aspects, n = list(names.values), len(names)
        ys = [vsfc_to_aspect_matrix(f["encoded_topic"], f[cfg["label_col"]], n) for f in frames]
    elif cfg["mode"] == "visfd":
        d = Path(cfg["visfd_dir"])
        frames = [pd.read_csv(d / f"{s}.csv") for s in ("train", "val", "test")]
        aspects = list(cfg["aspects"] or ASPECTS_VISFD)
        missing = [c for c in aspects if c not in frames[0].columns]
        if missing:
            raise KeyError(f"Thiếu cột khía cạnh trong {d}/train.csv: {missing}")
        ys = [f[aspects].to_numpy(int) for f in frames]
    else:
        raise ValueError(f"mode không hợp lệ: {cfg['mode']}")
    return (*frames, aspects, *ys)


def run(cfg):
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    name = run_name("absa", cfg["tag"])
    train, val, test, aspects, y_tr, y_va, y_te = load_frames(cfg)
    cfg["aspects"] = aspects                      # lưu vào checkpoint để suy luận về sau
    single = cfg["mode"] == "vsfc_topic"
    tc = cfg["text_col"]
    print(f"[{name}] thiết bị: {device} | mode {cfg['mode']} | khía cạnh: {aspects} | "
          f"train/val/test = {len(train)}/{len(val)}/{len(test)}")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    train_dl = make_loader(train[tc], y_tr, tok, cfg, shuffle=True)
    val_dl = make_loader(val[tc], y_va, tok, cfg, shuffle=False)
    test_dl = make_loader(test[tc], y_te, tok, cfg, shuffle=False)

    w = np.stack([balanced_class_weights(y_tr[:, j], cfg["n_states"], cfg["max_class_weight"])
                  for j in range(len(aspects))])
    print("class_weights theo khía cạnh (None, Neg, Neu, Pos):\n", w.round(2))
    loss_fn = MultiAspectLoss(torch.tensor(w, device=device)).to(device)

    model = PhoBERTABSA(cfg["model_name"], len(aspects), cfg["n_states"], cfg["dropout"]).to(device)
    wb = init_wandb(cfg, name)
    ckpt = Path(cfg["ckpt_dir"]) / f"{name}.pt"
    best_epoch, val_metrics, _ = fit(model, train_dl, val_dl, loss_fn,
                                     make_absa_eval_fn(device, aspects, single), cfg, ckpt, wb)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    probs, y_test = predict_probs(model, test_dl, device)
    pred = decode_single(probs) if single else probs.argmax(-1)
    test_metrics = pair_metrics(y_test, pred, aspects)
    if single:
        test_metrics.update(topic_metrics(y_test, pred))
    print(f"[{name}] TEST:", {k: round(v, 4) for k, v in test_metrics.items() if not isinstance(v, dict)})

    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    raw = test[cfg["raw_col"]] if cfg["raw_col"] in test else test[tc]
    absa_preds_dataframe(raw, test[tc], y_test, pred, aspects).to_csv(
        log_dir / f"{name}_test_preds.csv", index=False, encoding="utf-8-sig")
    result = {"name": name, "best_epoch": best_epoch, "val": val_metrics, "test": test_metrics, "cfg": cfg}
    (log_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    if wb is not None:
        wb.summary.update({f"test_{k}": v for k, v in test_metrics.items() if not isinstance(v, dict)})
        wb.finish()
    return result


def load_absa_for_inference(ckpt_path, device=None):
    def builder(cfg):
        return PhoBERTABSA(cfg["model_name"], len(cfg["aspects"]), cfg["n_states"], cfg["dropout"])
    return load_for_inference(ckpt_path, device, builder)


def predict_aspects(model, tok, cfg, texts, device):
    """Trả (trạng thái dự đoán (n, N), xác suất (n, N, 4)); texts đã tiền xử lý như lúc huấn luyện."""
    probs = predict_texts(model, tok, texts, device, cfg["max_length"])
    pred = decode_single(probs) if cfg["mode"] == "vsfc_topic" else probs.argmax(-1)
    return pred, probs


def main():
    p = build_parser(__doc__)
    p.add_argument("--mode", choices=["vsfc_topic", "visfd"])
    args = vars(p.parse_args())
    path = args.pop("config")
    run(load_cfg(args, "absa", ABSA_DEFAULTS, path))


if __name__ == "__main__":
    main()
