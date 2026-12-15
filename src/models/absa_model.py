"""Mở rộng: Phân tích cảm xúc theo khía cạnh (ABSA) bằng học đa nhiệm trên PhoBERT.

Hỗ trợ 2 kiến trúc (--arch):
  multitask (v2, mặc định): PhoBERTABSAMultiTask
      - Aspect-Specific Attention (N query học được cho N khía cạnh) + Gated Fusion với <s>.
      - 3 tác vụ đồng thời: (1) Aspect Polarity 4 trạng thái (Focal CE), (2) Aspect Detection (BCE),
        (3) Global Sentiment 3 lớp trên <s>.
      - Hỗ trợ Compositional Multi-Aspect Mixing (--mix-ratio) trên Train cho dữ liệu 1-chủ-đề UIT-VSFC.
  cls (v1, tương thích ngược): PhoBERTABSA
      - Encoder dùng chung + vector <s> + một Linear N*4.

Chạy:  python -m src.models.absa_model --tag multitask --batch-size 16
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.models.phobert import (
    DEFAULTS,
    PhoBERTClassifier,
    build_parser,
    fit,
    get_device,
    init_wandb,
    load_cfg,
    load_for_inference,
    make_loader,
    predict_probs,
    predict_texts,
    run_name,
)
from src.utils.sentiment_utils import (
    absa_preds_dataframe,
    balanced_class_weights,
    cls_metrics,
    decode_multi,
    decode_single,
    pair_metrics,
    set_seed,
    top_attended_tokens,
    topic_metrics,
    vsfc_to_aspect_matrix,
)

# 10 khía cạnh của UIT-ViSFD, chỉ dùng cho mode "visfd".
ASPECTS_VISFD = [
    "SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE",
    "STORAGE", "DESIGN", "PRICE", "GENERAL", "SER&ACC",
]

ABSA_DEFAULTS = {
    **DEFAULTS,
    "mode": "vsfc_topic",
    "aspects": None,
    "n_states": 4,
    "max_class_weight": 10.0,
    "monitor": "pair_f1",
    "visfd_dir": "data/processed_absa",
    "arch": "multitask",
    "attn_dim": 256,
    "focal_gamma": 1.5,
    "lambda_det": 0.5,
    "lambda_sent": 0.3,
    "mix_ratio": 0.35,
    "detect_threshold": 0.5,
    "multi_decode": False,
    "max_pos_weight": 5.0,
}

_CONTRAST_CONNS = (" , nhưng ", " , tuy_nhiên ", " , còn ")
_ADDITIVE_CONNS = (" , ", " , ngoài_ra ", " . ")


# --------------------------------------------------------------------------------------------
# Kiến trúc v1 (tương thích ngược)
# --------------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------------
# Kiến trúc v2: Aspect-Specific Attention + Gated Fusion + 3-Task Multi-Task ABSA
# --------------------------------------------------------------------------------------------
class AspectAttention(nn.Module):
    """Mỗi khía cạnh học một vector query riêng để chú ý lên các token liên quan trong câu."""

    def __init__(self, hidden_size, n_aspects, attn_dim=256):
        super().__init__()
        self.attn_dim = attn_dim
        self.key_proj = nn.Linear(hidden_size, attn_dim)
        self.queries = nn.Parameter(torch.empty(n_aspects, attn_dim))
        nn.init.xavier_uniform_(self.queries)

    def forward(self, hidden_states, attention_mask):
        # Tắt autocast trong khối attention để tránh tràn số fp16 khi mask và softmax
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            h_f32 = hidden_states.float()
            k = torch.tanh(self.key_proj(h_f32))
            scores = torch.einsum("nd,bld->bnl", self.queries.float(), k) / (self.attn_dim ** 0.5)
            scores = scores.masked_fill(attention_mask.unsqueeze(1) == 0, -1e9)
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("bnl,blh->bnh", attn, h_f32)
            return ctx, attn


class PhoBERTABSAMultiTask(nn.Module):
    """Encoder PhoBERT dùng chung + AspectAttention + Gated Fusion với <s> cho 3 tác vụ."""

    def __init__(self, model_name, n_aspects, n_states=4, dropout=0.1, attn_dim=256):
        super().__init__()
        self.n_aspects, self.n_states, self.attn_dim = n_aspects, n_states, attn_dim
        try:
            self.encoder = AutoModel.from_pretrained(model_name, use_kernels=False)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.aspect_attn = AspectAttention(h, n_aspects, attn_dim)
        self.gate = nn.Linear(2 * h, h)
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(dropout)
        self.aspect_heads = nn.ModuleList([nn.Linear(h, n_states) for _ in range(n_aspects)])
        self.detect_heads = nn.ModuleList([nn.Linear(h, 1) for _ in range(n_aspects)])
        self.sent_head = nn.Linear(h, 3)

    def forward(self, input_ids, attention_mask, return_attn=False):
        seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = seq[:, 0].float()
        ctx, attn = self.aspect_attn(seq, attention_mask)
        cls_exp = cls.unsqueeze(1).expand_as(ctx)
        g = torch.sigmoid(self.gate(torch.cat([ctx, cls_exp], dim=-1)))
        fused = self.dropout(self.norm(g * ctx + (1.0 - g) * cls_exp))

        aspect_logits = torch.stack([head(fused[:, j]) for j, head in enumerate(self.aspect_heads)], dim=1)
        detect_logits = torch.cat([head(fused[:, j]) for j, head in enumerate(self.detect_heads)], dim=1)
        sent_logits = self.sent_head(self.dropout(cls))

        out = {"aspect_logits": aspect_logits, "detect_logits": detect_logits, "sent_logits": sent_logits}
        if return_attn:
            out["attn"] = attn
        return out


class JointABSALoss(nn.Module):
    """Loss đa nhiệm 3 nhánh: Focal CE (aspect polarity) + BCE (aspect detection) + CE (global sentiment)."""

    def __init__(self, aspect_w, det_pos_w, sent_w, focal_gamma=1.5, lambda_det=0.5, lambda_sent=0.3):
        super().__init__()
        self.register_buffer("aspect_w", aspect_w)
        self.register_buffer("det_pos_w", det_pos_w)
        self.register_buffer("sent_w", sent_w)
        self.focal_gamma = float(focal_gamma)
        self.lambda_det = float(lambda_det)
        self.lambda_sent = float(lambda_sent)

    def _focal_ce(self, logits, targets, weight):
        logits = logits.float()
        ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
        if self.focal_gamma <= 0:
            return ce.mean()
        pt = torch.softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        return (((1.0 - pt) ** self.focal_gamma) * ce).mean()

    def forward(self, outputs, aspect_labels, sent_labels=None):
        a_logits = outputs["aspect_logits"]
        n = a_logits.size(1)
        l_aspect = sum(self._focal_ce(a_logits[:, j], aspect_labels[:, j], self.aspect_w[j]) for j in range(n)) / n

        det_targets = (aspect_labels > 0).float()
        l_det = F.binary_cross_entropy_with_logits(
            outputs["detect_logits"].float(), det_targets, pos_weight=self.det_pos_w
        )

        loss = l_aspect + self.lambda_det * l_det
        if sent_labels is not None and self.lambda_sent > 0 and (sent_labels >= 0).any():
            l_sent = F.cross_entropy(
                outputs["sent_logits"].float(), sent_labels, weight=self.sent_w, ignore_index=-100
            )
            loss = loss + self.lambda_sent * l_sent
        return loss


# --------------------------------------------------------------------------------------------
# Dữ liệu & Ghép câu đa khía cạnh (Compositional Multi-Aspect Mixing)
# --------------------------------------------------------------------------------------------
def build_multi_aspect_mix(texts, y_aspect, ratio=0.35, seed=42):
    """Ghép ngẫu nhiên 2 câu khác chủ đề thành câu đa khía cạnh; nhãn global sentiment gán -100."""
    texts = [str(t) if isinstance(t, str) else "" for t in texts]
    y_aspect = np.asarray(y_aspect, dtype=np.int64)
    n_mix = int(round(len(texts) * ratio))
    if n_mix <= 0 or len(texts) == 0:
        return [], np.zeros((0, y_aspect.shape[1]), dtype=np.int64), np.zeros(0, dtype=np.int64)

    topics = (y_aspect > 0).argmax(1)
    by_topic = {k: np.where(topics == k)[0] for k in range(y_aspect.shape[1])}
    avail = [k for k, idx in by_topic.items() if len(idx) > 0]
    if len(avail) < 2:
        return [], np.zeros((0, y_aspect.shape[1]), dtype=np.int64), np.zeros(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    mix_texts, mix_y = [], []
    for _ in range(n_mix):
        ta, tb = rng.choice(avail, size=2, replace=False)
        ia = int(rng.choice(by_topic[int(ta)]))
        ib = int(rng.choice(by_topic[int(tb)]))
        pa, pb = int(y_aspect[ia, int(ta)]), int(y_aspect[ib, int(tb)])
        conns = _CONTRAST_CONNS if {pa, pb} == {1, 3} else _ADDITIVE_CONNS
        conn = conns[int(rng.integers(0, len(conns)))]
        head = re.sub(r"[\s.,!?;:]+$", "", texts[ia].strip())
        tail = texts[ib].strip()
        mix_texts.append(f"{head}{conn}{tail}".strip())
        mix_y.append(y_aspect[ia] + y_aspect[ib])

    return mix_texts, np.asarray(mix_y, dtype=np.int64), np.full(len(mix_texts), -100, dtype=np.int64)


class MultiTaskDataset(Dataset):
    """Mỗi phần tử là (văn bản, ma trận nhãn khía cạnh (N,), nhãn cảm xúc toàn câu)."""

    def __init__(self, texts, y_aspect, sent_labels):
        self.texts = [str(t) if isinstance(t, str) else "" for t in texts]
        self.y_aspect = np.asarray(y_aspect, dtype=np.int64)
        self.sent_labels = np.asarray(sent_labels, dtype=np.int64)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.y_aspect[i], self.sent_labels[i]


def make_absa_loader(texts, y_aspect, sent_labels, tokenizer, cfg, shuffle):
    def collate(batch):
        batch_texts, a_lbls, s_lbls = zip(*batch)
        enc = tokenizer(list(batch_texts), padding=True, truncation=True, max_length=cfg["max_length"],
                        return_tensors="pt")
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "aspect_labels": torch.as_tensor(np.stack(a_lbls), dtype=torch.long),
            "sent_labels": torch.as_tensor(np.asarray(s_lbls), dtype=torch.long),
        }

    g = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(
        MultiTaskDataset(texts, y_aspect, sent_labels),
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        generator=g if shuffle else None,
        num_workers=cfg["num_workers"],
        collate_fn=collate,
    )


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


# --------------------------------------------------------------------------------------------
# Huấn luyện & đánh giá đa nhiệm
# --------------------------------------------------------------------------------------------
def make_absa_eval_fn(device, aspects, single):
    """eval_fn cho v1 (PhoBERTABSA)."""
    def eval_fn(model, loader):
        probs, y = predict_probs(model, loader, device)
        pred = decode_single(probs) if single else probs.argmax(-1)
        m = pair_metrics(y, pred, aspects)
        if single:
            m.update(topic_metrics(y, pred))
        return m
    return eval_fn


@torch.no_grad()
def predict_multitask(model, loader, device):
    """Trả (aspect_probs, detect_probs, sent_probs, y_aspect, y_sent)."""
    model.eval()
    ap, dp, sp, ya, ys = [], [], [], [], []
    for batch in loader:
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        ap.append(torch.softmax(out["aspect_logits"].float(), dim=-1).cpu().numpy())
        dp.append(torch.sigmoid(out["detect_logits"].float()).cpu().numpy())
        sp.append(torch.softmax(out["sent_logits"].float(), dim=-1).cpu().numpy())
        ya.append(batch["aspect_labels"].numpy())
        ys.append(batch["sent_labels"].numpy())
    return np.concatenate(ap), np.concatenate(dp), np.concatenate(sp), np.concatenate(ya), np.concatenate(ys)


def fit_multitask(model, train_dl, val_dl, loss_fn, aspects, single, cfg, ckpt_path, run=None):
    """Vòng huấn luyện cho PhoBERTABSAMultiTask với AdamW, warmup, AMP và early stopping."""
    device = next(model.parameters()).device
    no_decay = ("bias", "LayerNorm.weight")
    params = list(model.named_parameters())
    groups = [
        {"params": [p for n, p in params if not any(nd in n for nd in no_decay)], "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in params if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"])
    total = len(train_dl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    use_amp = bool(cfg["fp16"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, best_epoch, bad, best_metrics, history = -1.0, 0, 0, {}, []
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for batch in train_dl:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            a_lbl = batch["aspect_labels"].to(device)
            s_lbl = batch["sent_labels"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(ids, mask)
            loss = loss_fn(out, a_lbl, s_lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            run_loss += loss.item()

        ap, dp, sp, ya, ys = predict_multitask(model, val_dl, device)
        pred = decode_single(ap, dp) if single else decode_multi(ap, dp, cfg["detect_threshold"])
        metrics = pair_metrics(ya, pred, aspects)
        if single:
            metrics.update(topic_metrics(ya, pred))
        valid_s = ys >= 0
        if valid_s.any():
            metrics["aux_sent_macro_f1"] = cls_metrics(ys[valid_s], sp[valid_s].argmax(1))["macro_f1"]

        row = {
            "epoch": epoch,
            "train_loss": run_loss / len(train_dl),
            "lr": sched.get_last_lr()[0],
            "epoch_sec": time.time() - t0,
            **{f"val_{k}": v for k, v in metrics.items() if not isinstance(v, dict)},
        }
        history.append(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)
        if run is not None:
            run.log(row, step=epoch)

        score = metrics[cfg["monitor"]]
        if score > best + 1e-6:
            best, best_epoch, bad, best_metrics = score, epoch, 0, metrics
            torch.save({"state_dict": model.state_dict(), "cfg": cfg}, ckpt_path)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"Early stopping ở epoch {epoch} (tốt nhất: epoch {best_epoch}, "
                      f"{cfg['monitor']}={best:.4f})")
                break
    return best_epoch, best_metrics, history


def _run_cls(cfg, name, train, val, test, aspects, y_tr, y_va, y_te, single, device):
    """Nhánh v1 PhoBERTABSA giữ nguyên để tương thích ngược."""
    tc = cfg["text_col"]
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
    return model, pred, y_test, best_epoch, val_metrics, test_metrics, wb


def _run_multitask(cfg, name, train, val, test, aspects, y_tr, y_va, y_te, single, device):
    """Nhánh v2 PhoBERTABSAMultiTask với Aspect-Specific Attention và Compositional Mixing."""
    tc, lc = cfg["text_col"], cfg["label_col"]
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])

    tr_texts = list(train[tc])
    sent_tr = train[lc].to_numpy(np.int64) if single else np.full(len(train), -100, dtype=np.int64)
    sent_va = val[lc].to_numpy(np.int64) if single else np.full(len(val), -100, dtype=np.int64)
    sent_te = test[lc].to_numpy(np.int64) if single else np.full(len(test), -100, dtype=np.int64)

    y_tr_full = y_tr
    if single and cfg["mix_ratio"] > 0:
        mix_t, mix_y, mix_s = build_multi_aspect_mix(tr_texts, y_tr, cfg["mix_ratio"], cfg["seed"])
        if mix_t:
            tr_texts = tr_texts + mix_t
            y_tr_full = np.concatenate([y_tr, mix_y], axis=0)
            sent_tr = np.concatenate([sent_tr, mix_s], axis=0)
            cfg["multi_decode"] = True
            print(f"[{name}] ghép thêm {len(mix_t)} mẫu đa khía cạnh vào Train (tổng {len(tr_texts)} mẫu)")

    train_dl = make_absa_loader(tr_texts, y_tr_full, sent_tr, tok, cfg, shuffle=True)
    val_dl = make_absa_loader(val[tc], y_va, sent_va, tok, cfg, shuffle=False)
    test_dl = make_absa_loader(test[tc], y_te, sent_te, tok, cfg, shuffle=False)

    aspect_w = np.stack([
        balanced_class_weights(y_tr_full[:, j], cfg["n_states"], cfg["max_class_weight"])
        for j in range(len(aspects))
    ])
    pos_cnt = (y_tr_full > 0).sum(axis=0).astype(np.float32)
    neg_cnt = len(y_tr_full) - pos_cnt
    det_pos_w = np.clip(neg_cnt / np.maximum(pos_cnt, 1.0), 1.0, cfg["max_pos_weight"]).astype(np.float32)
    valid_s = sent_tr >= 0
    sent_w = balanced_class_weights(sent_tr[valid_s], 3) if valid_s.any() else np.ones(3, dtype=np.float32)

    print("aspect_w (None, Neg, Neu, Pos):\n", aspect_w.round(2))
    print("detect_pos_w:", det_pos_w.round(2), "| sent_w:", sent_w.round(2))

    loss_fn = JointABSALoss(
        torch.tensor(aspect_w, device=device),
        torch.tensor(det_pos_w, device=device),
        torch.tensor(sent_w, device=device),
        focal_gamma=cfg["focal_gamma"],
        lambda_det=cfg["lambda_det"],
        lambda_sent=cfg["lambda_sent"],
    ).to(device)

    model = PhoBERTABSAMultiTask(
        cfg["model_name"], len(aspects), cfg["n_states"], cfg["dropout"], cfg["attn_dim"]
    ).to(device)
    wb = init_wandb(cfg, name)
    ckpt = Path(cfg["ckpt_dir"]) / f"{name}.pt"
    best_epoch, val_metrics, _ = fit_multitask(model, train_dl, val_dl, loss_fn, aspects, single, cfg, ckpt, wb)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    ap, dp, sp, y_test, ys_test = predict_multitask(model, test_dl, device)
    pred = decode_single(ap, dp) if single else decode_multi(ap, dp, cfg["detect_threshold"])
    test_metrics = pair_metrics(y_test, pred, aspects)
    if single:
        test_metrics.update(topic_metrics(y_test, pred))

    multi_pred = decode_multi(ap, dp, cfg["detect_threshold"])
    multi_m = pair_metrics(y_test, multi_pred, aspects)
    test_metrics["multi_pair_f1"] = multi_m["pair_f1"]
    test_metrics["multi_detect_f1"] = multi_m["detect_f1"]
    if (ys_test >= 0).any():
        aux_m = cls_metrics(ys_test[ys_test >= 0], sp[ys_test >= 0].argmax(1))
        test_metrics["aux_sent_macro_f1"] = aux_m["macro_f1"]
        test_metrics["aux_sent_acc"] = aux_m["accuracy"]

    if single:
        bench_ratio = 500.0 / max(len(test), 1)
        bm_t, bm_y, bm_s = build_multi_aspect_mix(test[tc], y_te, bench_ratio, cfg["seed"] + 999)
        if bm_t:
            bm_dl = make_absa_loader(bm_t, bm_y, bm_s, tok, cfg, shuffle=False)
            bm_ap, bm_dp, _, bm_ya, _ = predict_multitask(model, bm_dl, device)
            bm_pred = decode_multi(bm_ap, bm_dp, cfg["detect_threshold"])
            bm_m = pair_metrics(bm_ya, bm_pred, aspects)
            test_metrics["multi_benchmark"] = {
                "n_samples": len(bm_t),
                "pair_precision": bm_m["pair_precision"],
                "pair_recall": bm_m["pair_recall"],
                "pair_f1": bm_m["pair_f1"],
                "detect_f1": bm_m["detect_f1"],
                "exact_match": float((bm_ya == bm_pred).all(axis=1).mean()),
            }
            print(f"[{name}] MULTI-ASPECT BENCHMARK ({len(bm_t)} câu):",
                  {k: round(v, 4) if isinstance(v, float) else v for k, v in test_metrics["multi_benchmark"].items()})

    return model, pred, y_test, best_epoch, val_metrics, test_metrics, wb


def run(cfg):
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    name = run_name("absa", cfg["tag"])
    train, val, test, aspects, y_tr, y_va, y_te = load_frames(cfg)
    cfg["aspects"] = aspects
    single = cfg["mode"] == "vsfc_topic"
    tc = cfg["text_col"]
    print(f"[{name}] thiết bị: {device} | arch: {cfg['arch']} | mode: {cfg['mode']} | "
          f"khía cạnh: {aspects} | train/val/test = {len(train)}/{len(val)}/{len(test)}")

    if cfg["arch"] == "cls":
        _, pred, y_test, best_epoch, val_metrics, test_metrics, wb = _run_cls(
            cfg, name, train, val, test, aspects, y_tr, y_va, y_te, single, device
        )
    else:
        _, pred, y_test, best_epoch, val_metrics, test_metrics, wb = _run_multitask(
            cfg, name, train, val, test, aspects, y_tr, y_va, y_te, single, device
        )

    print(f"[{name}] TEST:", {k: round(v, 4) for k, v in test_metrics.items() if not isinstance(v, dict)})
    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    raw = test[cfg["raw_col"]] if cfg["raw_col"] in test else test[tc]
    absa_preds_dataframe(raw, test[tc], y_test, pred, aspects).to_csv(
        log_dir / f"{name}_test_preds.csv", index=False, encoding="utf-8-sig"
    )
    result = {"name": name, "best_epoch": best_epoch, "val": val_metrics, "test": test_metrics, "cfg": cfg}
    (log_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    if wb is not None:
        wb.summary.update({f"test_{k}": v for k, v in test_metrics.items() if not isinstance(v, dict)})
        wb.finish()
    return result


# --------------------------------------------------------------------------------------------
# Suy luận (tương thích cả checkpoint v1 cls và v2 multitask)
# --------------------------------------------------------------------------------------------
def load_absa_for_inference(ckpt_path, device=None):
    def builder(cfg):
        if cfg.get("arch", "cls") == "multitask":
            return PhoBERTABSAMultiTask(
                cfg["model_name"], len(cfg["aspects"]), cfg["n_states"], cfg["dropout"], cfg.get("attn_dim", 256)
            )
        return PhoBERTABSA(cfg["model_name"], len(cfg["aspects"]), cfg["n_states"], cfg["dropout"])

    return load_for_inference(ckpt_path, device, builder)


@torch.no_grad()
def predict_aspects(model, tok, cfg, texts, device, return_details=False):
    """Trả (pred, probs) hoặc (pred, probs, details) khi return_details=True."""
    if isinstance(model, PhoBERTABSAMultiTask):
        model.eval()
        enc = tok(list(texts), padding=True, truncation=True, max_length=cfg["max_length"], return_tensors="pt")
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        out = model(ids, mask, return_attn=return_details)
        probs = torch.softmax(out["aspect_logits"].float(), dim=-1).cpu().numpy()
        detect_probs = torch.sigmoid(out["detect_logits"].float()).cpu().numpy()
        sent_probs = torch.softmax(out["sent_logits"].float(), dim=-1).cpu().numpy()
        use_multi = cfg.get("multi_decode", False) or cfg.get("mode") == "visfd"
        if use_multi:
            pred = decode_multi(probs, detect_probs, threshold=float(cfg.get("detect_threshold", 0.5)))
        else:
            pred = decode_single(probs, detect_probs)
        if not return_details:
            return pred, probs

        keywords = []
        if "attn" in out:
            attn_np = out["attn"].cpu().numpy()
            for i in range(len(texts)):
                toks = tok.convert_ids_to_tokens(enc["input_ids"][i].tolist())
                keywords.append([top_attended_tokens(toks, attn_np[i, j], top_k=3) for j in range(len(cfg["aspects"]))])
        return pred, probs, {"detect_probs": detect_probs, "sent_probs": sent_probs, "keywords": keywords}

    # Đường dẫn tương thích v1 (PhoBERTABSA / _HubPhoBERT)
    probs = predict_texts(model, tok, texts, device, cfg["max_length"])
    pred = decode_single(probs) if cfg.get("mode", "vsfc_topic") == "vsfc_topic" else probs.argmax(-1)
    if not return_details:
        return pred, probs
    return pred, probs, {"detect_probs": 1.0 - probs[:, :, 0], "sent_probs": None, "keywords": None}


def main():
    p = build_parser(__doc__)
    p.add_argument("--mode", choices=["vsfc_topic", "visfd"])
    p.add_argument("--arch", choices=["multitask", "cls"])
    p.add_argument("--attn-dim", dest="attn_dim", type=int)
    p.add_argument("--focal-gamma", dest="focal_gamma", type=float)
    p.add_argument("--lambda-det", dest="lambda_det", type=float)
    p.add_argument("--lambda-sent", dest="lambda_sent", type=float)
    p.add_argument("--mix-ratio", dest="mix_ratio", type=float)
    p.add_argument("--detect-threshold", dest="detect_threshold", type=float)
    args = vars(p.parse_args())
    path = args.pop("config")
    run(load_cfg(args, "absa", ABSA_DEFAULTS, path))


if __name__ == "__main__":
    main()
