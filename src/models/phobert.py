"""Nhánh 3: Fine-tuning vinai/phobert-base-v2 cho phân loại cảm xúc 3 lớp.

Chạy từ thư mục gốc của repo:
    python -m src.models.phobert --wandb                                   # mô hình chính
    python -m src.models.phobert --text-col clean_syllable --tag syllable  # Ablation 1 (âm tiết)
    python -m src.models.phobert --text-col clean_no_accent --tag noaccent # Ablation 2 (không dấu)

Quy ước của nhóm: max_length=128, lr=2e-5, AdamW + warmup, early stopping theo val_macro_f1,
class_weights tính trên Train, set_seed(42). Kết quả test: logs/phobert[_tag]_test_preds.csv.
Các hàm `fit`, `predict_probs`, `load_cfg` được absa_model.py dùng lại.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.utils.sentiment_utils import balanced_class_weights, cls_metrics, preds_dataframe, set_seed

MODEL_NAME = "vinai/phobert-base-v2"

DEFAULTS = dict(
    model_name=MODEL_NAME, text_col="clean_word_keep_punct", label_col="label", raw_col="raw_text",
    max_length=128, batch_size=32, lr=2e-5, weight_decay=0.01, warmup_ratio=0.1, epochs=10,
    patience=3, dropout=0.1, max_grad_norm=1.0, seed=42, fp16=True, num_workers=0,
    train_path="data/processed/train.csv", val_path="data/processed/val.csv",
    test_path="data/processed/test.csv", ckpt_dir="models/checkpoints", log_dir="logs", tag="",
    monitor="macro_f1", wandb=False, wandb_project="dl-nhom18-topic6-sentiment", device="auto",
)


def load_cfg(cli, section="phobert", defaults=None, path="configs/config.yaml"):
    """Ưu tiên: tham số dòng lệnh > configs/config.yaml > mặc định.

    Ánh xạ từ cấu trúc config.yaml của nhóm: project.{seed,device}, paths.*, models.<section>.*,
    training.{batch_size,epochs,early_stopping_patience,wandb_project}.
    """
    cfg = dict(defaults or DEFAULTS)
    p = Path(path)
    if p.exists():
        y = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        proj, paths, tr = y.get("project", {}), y.get("paths", {}), y.get("training", {})
        mdl = (y.get("models", {}) or {}).get(section, {}) or {}
        pairs = [(proj, "seed", "seed"), (proj, "device", "device"),
                 (paths, "train_data", "train_path"), (paths, "val_data", "val_path"),
                 (paths, "test_data", "test_path"), (paths, "checkpoints_dir", "ckpt_dir"),
                 (paths, "logs_dir", "log_dir"),
                 (tr, "batch_size", "batch_size"), (tr, "epochs", "epochs"),
                 (tr, "early_stopping_patience", "patience"), (tr, "wandb_project", "wandb_project"),
                 (mdl, "pretrained_name", "model_name"), (mdl, "max_length", "max_length"),
                 (mdl, "learning_rate", "lr"), (mdl, "weight_decay", "weight_decay"),
                 (mdl, "warmup_ratio", "warmup_ratio")]
        for src, key, dst in pairs:
            if key in src:
                cfg[dst] = src[key]
        for k, v in mdl.items():          # khóa khác cùng tên với DEFAULTS (vd. dropout, aspects) cũng được nhận
            if k in cfg and k not in {s for _, s, _ in pairs}:
                cfg[k] = v
    cfg.update({k: v for k, v in cli.items() if v is not None})
    return cfg


def get_device(name="auto"):
    """'cuda' tự lùi về CPU nếu máy không có GPU (đúng ghi chú trong config.yaml)."""
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device(name if name not in ("auto", "cuda") else "cpu")


def run_name(base, tag):
    return base + (f"_{tag}" if tag else "")


class TextDataset(Dataset):
    """Mỗi phần tử là (văn bản, nhãn); nhãn có thể là số nguyên hoặc vector (cho ABSA)."""

    def __init__(self, texts, labels):
        self.texts = [str(t) if isinstance(t, str) else "" for t in texts]
        self.labels = np.asarray(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


def make_collate(tokenizer, max_length):
    """Padding động theo batch (nhanh hơn pad cố định 128)."""
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "labels": torch.as_tensor(np.stack(labels), dtype=torch.long)}
    return collate


def make_loader(texts, labels, tokenizer, cfg, shuffle):
    g = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(TextDataset(texts, labels), batch_size=cfg["batch_size"], shuffle=shuffle,
                      generator=g if shuffle else None, num_workers=cfg["num_workers"],
                      collate_fn=make_collate(tokenizer, cfg["max_length"]))


class PhoBERTClassifier(nn.Module):
    """PhoBERT + dropout + một lớp tuyến tính trên vector <s> (CLS) của lớp cuối."""

    def __init__(self, model_name=MODEL_NAME, n_outputs=3, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, n_outputs)

    def features(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]

    def forward(self, input_ids, attention_mask):
        return self.head(self.dropout(self.features(input_ids, attention_mask)))


@torch.no_grad()
def predict_probs(model, loader, device):
    """Trả (xác suất softmax theo chiều cuối, nhãn thật)."""
    model.eval()
    probs, ys = [], []
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        ys.append(batch["labels"].numpy())
    return np.concatenate(probs), np.concatenate(ys)


def make_eval_fn(device):
    def eval_fn(model, loader):
        probs, y = predict_probs(model, loader, device)
        m = cls_metrics(y, probs.argmax(1))
        m["nll"] = float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())
        return m
    return eval_fn


def fit(model, train_dl, val_dl, loss_fn, eval_fn, cfg, ckpt_path, run=None):
    """Vòng huấn luyện chuẩn: AdamW + warmup tuyến tính, AMP, cắt gradient, early stopping.

    Lưu trọng số tốt nhất theo cfg['monitor'] vào ckpt_path; trả (epoch_tốt_nhất, metrics, lịch_sử).
    """
    device = next(model.parameters()).device
    no_decay = ("bias", "LayerNorm.weight")
    params = list(model.named_parameters())
    groups = [
        {"params": [p for n, p in params if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg["weight_decay"]},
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
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch["input_ids"], batch["attention_mask"])
            loss = loss_fn(logits.float(), batch["labels"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            run_loss += loss.item()
        metrics = eval_fn(model, val_dl)
        row = {"epoch": epoch, "train_loss": run_loss / len(train_dl), "lr": sched.get_last_lr()[0],
               "epoch_sec": time.time() - t0, **{f"val_{k}": v for k, v in metrics.items()
                                                  if not isinstance(v, dict)}}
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


def init_wandb(cfg, name):
    if not cfg["wandb"]:
        return None
    from src.utils.logger import WandbLogger

    wb = WandbLogger(project=cfg["wandb_project"], run_name=name, config=cfg, enabled=True)
    return wb if wb.enabled else None


class HubPhoBERT(nn.Module):
    """Dựng lại kiến trúc PhoBERT / PhoBERTABSA từ HuggingFace Hub export (safetensors + heads.json)."""

    def __init__(self, config, n_outputs, dropout=0.1, reshape_shape=None):
        super().__init__()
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


def load_from_hub(hub_repo, device, need_phobert=True, need_absa=False):
    """Tải và dựng PhoBERT / ABSA từ repo HuggingFace Hub công khai (fallback local_files_only khi mất mạng)."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig

    try:
        hub_dir = Path(snapshot_download(repo_id=hub_repo))
    except Exception:
        hub_dir = Path(snapshot_download(repo_id=hub_repo, local_files_only=True))

    heads = json.loads((hub_dir / "heads.json").read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(hub_dir)
    tok = AutoTokenizer.from_pretrained(hub_dir)

    loaded = {}
    if need_phobert and (hub_dir / "sentiment.safetensors").exists() and "sentiment" in heads:
        scfg = dict(heads["sentiment"])
        model = HubPhoBERT(
            config=config,
            n_outputs=int(scfg.get("n_outputs", 3)),
            dropout=float(scfg.get("dropout", 0.1)),
        )
        model.load_state_dict(load_file(str(hub_dir / "sentiment.safetensors"), device="cpu"), strict=True)
        loaded["phobert"] = (model.to(device).eval(), tok, scfg)

    if need_absa and (hub_dir / "absa.safetensors").exists() and "absa" in heads:
        acfg = dict(heads["absa"])
        aspects = list(acfg["aspects"])
        n_states = int(acfg.get("n_states", 4))
        a_model = HubPhoBERT(
            config=config,
            n_outputs=int(acfg.get("n_outputs", len(aspects) * n_states)),
            dropout=float(acfg.get("dropout", 0.1)),
            reshape_shape=(len(aspects), n_states),
        )
        a_model.load_state_dict(load_file(str(hub_dir / "absa.safetensors"), device="cpu"), strict=True)
        loaded["absa"] = (a_model.to(device).eval(), tok, acfg)

    return loaded


def run(cfg):
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    name = run_name("phobert", cfg["tag"])
    train, val, test = (pd.read_csv(cfg[k]) for k in ("train_path", "val_path", "test_path"))
    tc, lc = cfg["text_col"], cfg["label_col"]
    print(f"[{name}] thiết bị: {device} | cột văn bản: {tc} | train/val/test = "
          f"{len(train)}/{len(val)}/{len(test)}")

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    train_dl = make_loader(train[tc], train[lc], tok, cfg, shuffle=True)
    val_dl = make_loader(val[tc], val[lc], tok, cfg, shuffle=False)
    test_dl = make_loader(test[tc], test[lc], tok, cfg, shuffle=False)

    weights = torch.tensor(balanced_class_weights(train[lc], 3), device=device)
    print("class_weights (Neg, Neu, Pos):", weights.cpu().numpy().round(3))
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = PhoBERTClassifier(cfg["model_name"], 3, cfg["dropout"]).to(device)
    wb = init_wandb(cfg, name)
    ckpt = Path(cfg["ckpt_dir"]) / f"{name}.pt"
    best_epoch, val_metrics, history = fit(model, train_dl, val_dl, loss_fn, make_eval_fn(device), cfg, ckpt, wb)

    # Đánh giá trên Test bằng trọng số tốt nhất theo Val
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    probs, y = predict_probs(model, test_dl, device)
    test_metrics = cls_metrics(y, probs.argmax(1))
    print(f"[{name}] TEST:", {k: round(v, 4) for k, v in test_metrics.items()})

    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    raw = test[cfg["raw_col"]] if cfg["raw_col"] in test else test[tc]
    preds_dataframe(raw, test[tc], y, probs).to_csv(log_dir / f"{name}_test_preds.csv", index=False,
                                                    encoding="utf-8-sig")
    result = {"name": name, "best_epoch": best_epoch, "val": val_metrics, "test": test_metrics,
              "history": history, "cfg": cfg}
    (log_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                                  encoding="utf-8")
    if wb is not None:
        wb.summary.update({f"test_{k}": v for k, v in test_metrics.items()})
        wb.finish()
    return result


def load_for_inference(ckpt_path, device=None, builder=None):
    """Nạp checkpoint đã huấn luyện. `builder(cfg)` cho phép ABSA dựng mô hình khác."""
    device = device or get_device()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = builder(cfg) if builder else PhoBERTClassifier(cfg["model_name"], 3, cfg["dropout"])
    model.load_state_dict(ck["state_dict"])
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    return model.to(device).eval(), tok, cfg


@torch.no_grad()
def predict_texts(model, tok, texts, device, max_length=128):
    """texts đã tiền xử lý giống lúc huấn luyện -> xác suất (n, ...)."""
    enc = tok(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    return torch.softmax(logits.float(), dim=-1).cpu().numpy()


def build_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--text-col", dest="text_col")
    p.add_argument("--tag")
    p.add_argument("--train-path", dest="train_path")
    p.add_argument("--val-path", dest="val_path")
    p.add_argument("--test-path", dest="test_path")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", dest="batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--patience", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--max-length", dest="max_length", type=int)
    p.add_argument("--wandb", action="store_true", default=None)
    p.add_argument("--no-fp16", dest="fp16", action="store_false", default=None)
    p.add_argument("--config", default="configs/config.yaml")
    return p


def main():
    args = vars(build_parser(__doc__).parse_args())
    path = args.pop("config")
    run(load_cfg(args, "phobert", DEFAULTS, path))


if __name__ == "__main__":
    main()
