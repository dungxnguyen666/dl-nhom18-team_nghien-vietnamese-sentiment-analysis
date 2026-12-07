"""Nhánh 2: BiLSTM + Pretrained PhoW2V (300 chiều) cho phân loại cảm xúc 3 lớp (TV2).

Chạy từ thư mục gốc của repo:
    python -m src.models.bilstm                                          # mô hình chính (word-level)
    python -m src.models.bilstm --text-col clean_syllable --tag syllable  # Ablation 1 (âm tiết)
    python -m src.models.bilstm --pooling mean --tag mean                 # so sánh kiểu pooling
    python -m src.models.bilstm --no-pretrained --tag random              # embedding khởi tạo ngẫu nhiên
    python -m src.models.bilstm --wandb                                   # ghi log lên W&B

Quy ước của nhóm: vocab xây từ Train (0 = <pad>, 1 = <unk>), BiLSTM 2 lớp, dropout 0.3, có Masking
để <pad> không ảnh hưởng tới LSTM và pooling, class_weights tính trên Train, early stopping theo
val_macro_f1, set_seed(42). Kết quả test: logs/bilstm[_tag]_test_preds.csv và _metrics.json.
"""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.models.phobert import build_parser, get_device, init_wandb, load_cfg, run_name
from src.utils.sentiment_utils import balanced_class_weights, cls_metrics, preds_dataframe, set_seed

PAD, UNK = "<pad>", "<unk>"

DEFAULTS = dict(
    text_col="clean_word_nopunct", label_col="label", raw_col="raw_text",
    embedding_dim=300, hidden_dim=128, num_layers=2, dropout=0.3, bidirectional=True,
    freeze_embeddings=False, pooling="attention", vocab_size=15000, min_freq=1,
    max_length=100, batch_size=32, lr=1e-3, weight_decay=0.0, epochs=15,
    patience=3, max_grad_norm=5.0, seed=42, num_workers=0,
    pretrained=True, emb_path=None,
    train_path="data/processed/train.csv", val_path="data/processed/val.csv",
    test_path="data/processed/test.csv", ckpt_dir="models/checkpoints", log_dir="logs", tag="",
    monitor="macro_f1", wandb=False, wandb_project="dl-nhom18-topic6-sentiment", device="auto",
)


# --------------------------------------------------------------------------------------------
# Bước 2a: Vocabulary
# --------------------------------------------------------------------------------------------
def tokenize(text):
    """Dữ liệu đã được cleaner.py tách từ (từ ghép nối bằng '_'), chỉ cần tách theo khoảng trắng."""
    return str(text).split() if isinstance(text, str) else []


class Vocab:
    """Ánh xạ token <-> id. Chỉ xây từ tập Train để tránh rò rỉ thông tin từ Val/Test."""

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, max_size=15000, min_freq=1):
        counter = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counter.most_common() if c >= min_freq]
        return cls([PAD, UNK] + words[: max_size - 2])

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_length):
        ids = [self.stoi.get(tok, 1) for tok in tokenize(text)][:max_length]
        return ids or [1]  # câu rỗng -> một token <unk>, tránh độ dài 0 khi pack

    def save(self, path):
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------------
# Bước 2b: Nạp PhoW2V
# --------------------------------------------------------------------------------------------
def load_pretrained_embeddings(vocab, path, dim=300, seed=42, cache_dir=None):
    """Tạo ma trận embedding [len(vocab), dim] từ file word2vec dạng text (PhoW2V).

    - File PhoW2V rất lớn (3,6-5,8 GB) nên chỉ đọc dòng của những token cần, không nạp cả file.
    - Từ ghép không có trong PhoW2V (vd. 'giáo_trình') -> lấy trung bình vector các âm tiết.
    - Từ hoàn toàn không có -> khởi tạo ngẫu nhiên N(0, 0.1); <pad> = vector 0.
    - Kết quả được cache thành .npy cạnh file gốc để các lần chạy sau nạp tức thì.
    Trả về (ma_trận, thống_kê_độ_phủ).
    """
    path = Path(path)
    key = hashlib.md5(("\n".join(vocab.itos) + path.name).encode("utf-8")).hexdigest()[:10]
    cache = Path(cache_dir or path.parent) / f"cache_{path.stem}_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        print(f"Nạp embedding từ cache: {cache}")
        return z["matrix"], json.loads(str(z["stats"]))

    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Tải PhoW2V vào data/embeddings/ "
                                f"hoặc chạy với --no-pretrained.")
    needed = {w.encode("utf-8") for w in vocab.itos[2:]}
    needed |= {s.encode("utf-8") for w in vocab.itos[2:] if "_" in w for s in w.split("_")}
    found = {}
    print(f"Quét {path.name} một lần để tạo cache (chỉ lấy {len(needed)} token cần thiết)...")
    # Đọc nhị phân + chỉ giải mã dòng cần thiết: nhanh hơn nhiều so với đọc text cả file
    with path.open("rb") as f, tqdm(total=path.stat().st_size, unit="B", unit_scale=True,
                                    desc="Quét PhoW2V") as bar:
        head = f.readline()
        bar.update(len(head))
        header = head.split()
        file_dim = int(header[1]) if len(header) == 2 else len(header) - 1
        if file_dim != dim:
            raise ValueError(f"File có {file_dim} chiều nhưng embedding_dim={dim}")
        chunk = 0
        for line in f:
            chunk += len(line)
            if chunk >= 1 << 24:            # cập nhật thanh tiến trình mỗi ~16 MB
                bar.update(chunk)
                chunk = 0
            word, _, rest = line.rstrip().partition(b" ")
            if word in needed and word not in found:
                vec = np.asarray(rest.split(b" "), dtype=np.float32)
                if vec.shape[0] == dim:
                    found[word] = vec
            if len(found) == len(needed):   # đã đủ hết token cần -> dừng sớm
                break
        bar.update(chunk)
    found = {k.decode("utf-8"): v for k, v in found.items()}

    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    matrix[0] = 0.0
    exact = composed = 0
    for i, w in enumerate(vocab.itos[2:], start=2):
        if w in found:
            matrix[i], exact = found[w], exact + 1
        elif "_" in w:
            parts = [found[s] for s in w.split("_") if s in found]
            if parts:
                matrix[i], composed = np.mean(parts, axis=0), composed + 1
    n = len(vocab) - 2
    stats = {"vocab": n, "exact": exact, "composed": composed, "oov": n - exact - composed,
             "coverage": round((exact + composed) / max(n, 1), 4)}
    np.savez(cache, matrix=matrix, stats=json.dumps(stats))
    return matrix, stats


# --------------------------------------------------------------------------------------------
# Bước 3: Dataset / DataLoader
# --------------------------------------------------------------------------------------------
class SeqDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_length):
        self.ids = [vocab.encode(t, max_length) for t in texts]
        self.labels = np.asarray(labels).astype(int)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def collate(batch):
    """Padding động theo câu dài nhất trong batch; attention_mask = 1 ở token thật, 0 ở <pad>."""
    seqs, labels = zip(*batch)
    L = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.as_tensor(s)
    return {"input_ids": ids, "attention_mask": (ids != 0).long(),
            "labels": torch.as_tensor(labels, dtype=torch.long)}


def make_loader(texts, labels, vocab, cfg, shuffle):
    g = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(SeqDataset(texts, labels, vocab, cfg["max_length"]), batch_size=cfg["batch_size"],
                      shuffle=shuffle, generator=g if shuffle else None,
                      num_workers=cfg["num_workers"], collate_fn=collate)


# --------------------------------------------------------------------------------------------
# Bước 4: Mô hình BiLSTM có Masking + Pooling/Attention
# --------------------------------------------------------------------------------------------
class BiLSTMClassifier(nn.Module):
    """Embedding -> Dropout -> BiLSTM (packed) -> Pooling có mask -> Dropout -> Linear(3).

    pooling: 'attention' (additive attention, Bahdanau-style), 'mean', 'max' hoặc 'last'.
    """

    def __init__(self, vocab_size, embedding_dim=300, hidden_dim=128, num_layers=2, dropout=0.3,
                 bidirectional=True, pooling="attention", n_classes=3, embeddings=None,
                 freeze_embeddings=False):
        super().__init__()
        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embeddings is not None:
            self.embedding.weight.data.copy_(torch.as_tensor(embeddings))
        self.embedding.weight.requires_grad = not freeze_embeddings
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        if pooling == "attention":
            self.att_proj = nn.Linear(out_dim, out_dim)
            self.att_v = nn.Linear(out_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, n_classes)

    def encode(self, input_ids, attention_mask):
        """Trả (vector câu [B, out_dim], trọng số attention [B, L] hoặc None)."""
        mask = attention_mask.bool()
        lengths = mask.sum(1).clamp(min=1).cpu()
        x = self.emb_dropout(self.embedding(input_ids))
        # Masking mức LSTM: pack để LSTM dừng ở token thật cuối cùng, không đọc <pad>
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, (h_n, _) = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))

        # Masking mức pooling: vị trí <pad> không được tính vào vector câu
        alpha = None
        if self.pooling == "attention":
            scores = self.att_v(torch.tanh(self.att_proj(out))).squeeze(-1)
            scores = scores.masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(scores, dim=1)
            sent = torch.bmm(alpha.unsqueeze(1), out).squeeze(1)
        elif self.pooling == "mean":
            m = mask.unsqueeze(-1).float()
            sent = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        elif self.pooling == "max":
            sent = out.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        elif self.pooling == "last":
            # trạng thái ẩn cuối của lớp trên cùng, nối 2 chiều (xuôi + ngược)
            sent = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.lstm.bidirectional else h_n[-1]
        else:
            raise ValueError(f"pooling không hợp lệ: {self.pooling}")
        return sent, alpha

    def forward(self, input_ids, attention_mask, return_attention=False):
        sent, alpha = self.encode(input_ids, attention_mask)
        logits = self.head(self.dropout(sent))
        return (logits, alpha) if return_attention else logits


def build_model(cfg, vocab_size, embeddings=None):
    return BiLSTMClassifier(vocab_size, cfg["embedding_dim"], cfg["hidden_dim"], cfg["num_layers"],
                            cfg["dropout"], cfg["bidirectional"], cfg["pooling"], 3, embeddings,
                            cfg["freeze_embeddings"])


def default_emb_path(text_col, config_path="configs/config.yaml"):
    """Cột âm tiết -> PhoW2V syllables; các cột còn lại -> PhoW2V words (theo configs/config.yaml)."""
    paths = {}
    if Path(config_path).exists():
        paths = (yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}).get("paths", {})
    if "syllable" in text_col:
        return paths.get("pretrained_w2v_syllable", "data/embeddings/word2vec_vi_syllables_300dims.txt")
    return paths.get("pretrained_w2v", "data/embeddings/word2vec_vi_words_300dims.txt")


# --------------------------------------------------------------------------------------------
# Bước 5: Huấn luyện (Adam, cắt gradient, early stopping theo val_macro_f1) có thanh tiến trình
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def predict_probs(model, loader, device, desc="Dự đoán"):
    """Trả (xác suất softmax [n, 3], nhãn thật [n])."""
    model.eval()
    probs, ys = [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        ys.append(batch["labels"].numpy())
    return np.concatenate(probs), np.concatenate(ys)


def evaluate(model, loader, device, desc="Đánh giá Val"):
    probs, y = predict_probs(model, loader, device, desc)
    m = cls_metrics(y, probs.argmax(1))
    m["nll"] = float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())
    return m


def train_model(model, train_dl, val_dl, loss_fn, cfg, ckpt_path, device, run=None):
    """Mỗi epoch: train (thanh tiến trình theo batch) -> đánh giá Val -> lưu checkpoint nếu tốt hơn.

    Trả (epoch_tốt_nhất, metrics_val_tốt_nhất, lịch_sử).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_epoch, bad, best_metrics, history = -1.0, 0, 0, {}, []
    epoch_bar = tqdm(range(1, cfg["epochs"] + 1), desc="Tổng tiến độ", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        bar = tqdm(train_dl, desc=f"Epoch {epoch}/{cfg['epochs']}", unit="batch", leave=False)
        for batch in bar:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch["input_ids"], batch["attention_mask"]), batch["labels"])
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            opt.step()
            run_loss, n = run_loss + loss.item(), n + 1
            bar.set_postfix(loss=f"{run_loss / n:.4f}")

        metrics = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": run_loss / n, "epoch_sec": time.time() - t0,
               **{f"val_{k}": v for k, v in metrics.items()}}
        history.append(row)
        if run is not None:
            run.log(row, step=epoch)

        score = metrics[cfg["monitor"]]
        improved = score > best + 1e-6
        if improved:
            best, best_epoch, bad, best_metrics = score, epoch, 0, metrics
            torch.save({"state_dict": model.state_dict(), "cfg": cfg}, ckpt_path)
        else:
            bad += 1
        tqdm.write(f"Epoch {epoch:>2} | loss {row['train_loss']:.4f} | val acc {metrics['accuracy']:.4f} "
                   f"| val macro-F1 {metrics['macro_f1']:.4f} | {row['epoch_sec']:.0f}s"
                   + ("  ✔ lưu checkpoint" if improved else f"  (không cải thiện {bad}/{cfg['patience']})"))
        epoch_bar.set_postfix(best_f1=f"{best:.4f}", best_epoch=best_epoch)
        if bad >= cfg["patience"]:
            tqdm.write(f"⏹ Early stopping ở epoch {epoch} (tốt nhất: epoch {best_epoch}, "
                       f"{cfg['monitor']}={best:.4f})")
            break
    epoch_bar.close()
    return best_epoch, best_metrics, history


# --------------------------------------------------------------------------------------------
# Bước 6: Quy trình đầy đủ: huấn luyện -> đánh giá Test -> xuất log
# --------------------------------------------------------------------------------------------
def run(cfg, config_path="configs/config.yaml"):
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    name = run_name("bilstm", cfg["tag"])
    train, val, test = (pd.read_csv(cfg[k]) for k in ("train_path", "val_path", "test_path"))
    tc, lc = cfg["text_col"], cfg["label_col"]
    print(f"[{name}] thiết bị: {device} | cột văn bản: {tc} | pooling: {cfg['pooling']} | "
          f"train/val/test = {len(train)}/{len(val)}/{len(test)}")

    vocab = Vocab.build(train[tc], cfg["vocab_size"], cfg["min_freq"])
    embeddings, emb_stats = None, {"coverage": 0.0, "note": "random init"}
    if cfg["pretrained"]:
        cfg["emb_path"] = cfg["emb_path"] or default_emb_path(tc, config_path)
        embeddings, emb_stats = load_pretrained_embeddings(vocab, cfg["emb_path"], cfg["embedding_dim"],
                                                           cfg["seed"])
    print(f"Vocab: {len(vocab)} token | độ phủ PhoW2V: {emb_stats}")

    train_dl = make_loader(train[tc], train[lc], vocab, cfg, shuffle=True)
    val_dl = make_loader(val[tc], val[lc], vocab, cfg, shuffle=False)
    test_dl = make_loader(test[tc], test[lc], vocab, cfg, shuffle=False)

    weights = torch.tensor(balanced_class_weights(train[lc], 3), device=device)
    print("class_weights (Neg, Neu, Pos):", weights.cpu().numpy().round(3))
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = build_model(cfg, len(vocab), embeddings).to(device)
    print(f"Số tham số huấn luyện: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    wb = init_wandb(cfg, name)
    ckpt = Path(cfg["ckpt_dir"]) / f"{name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    vocab.save(ckpt.with_suffix(".vocab.json"))
    best_epoch, val_metrics, history = train_model(model, train_dl, val_dl, loss_fn, cfg, ckpt, device, wb)

    # Đánh giá trên Test bằng trọng số tốt nhất theo Val
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    probs, y = predict_probs(model, test_dl, device, desc="Đánh giá Test")
    test_metrics = cls_metrics(y, probs.argmax(1))
    print(f"[{name}] TEST:", {k: round(v, 4) for k, v in test_metrics.items()})

    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    raw = test[cfg["raw_col"]] if cfg["raw_col"] in test else test[tc]
    preds_dataframe(raw, test[tc], y, probs).to_csv(log_dir / f"{name}_test_preds.csv", index=False,
                                                    encoding="utf-8-sig")
    result = {"name": name, "best_epoch": best_epoch, "val": val_metrics, "test": test_metrics,
              "embedding": emb_stats, "history": history, "cfg": cfg}
    (log_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                                  encoding="utf-8")
    if wb is not None:
        wb.summary.update({f"test_{k}": v for k, v in test_metrics.items()})
        wb.finish()
    return result


# --------------------------------------------------------------------------------------------
# Suy luận (dùng cho Gradio và phân tích lỗi)
# --------------------------------------------------------------------------------------------
def load_for_inference(ckpt_path, device=None):
    """Nạp checkpoint + vocab đã lưu; không cần file PhoW2V vì embedding nằm trong state_dict."""
    device = device or get_device()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    vocab = Vocab.load(Path(ckpt_path).with_suffix(".vocab.json"))
    model = build_model(ck["cfg"], len(vocab))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), vocab, ck["cfg"]


@torch.no_grad()
def predict_texts(model, vocab, texts, device, max_length=100, return_attention=False):
    """texts đã tiền xử lý giống lúc huấn luyện -> xác suất (n, 3) [và trọng số attention]."""
    batch = collate([(vocab.encode(t, max_length), 0) for t in texts])
    logits, alpha = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                          return_attention=True)
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    if not return_attention:
        return probs
    return probs, (alpha.cpu().numpy() if alpha is not None else None)


def main():
    p = build_parser(__doc__)
    p.add_argument("--pooling", choices=["attention", "mean", "max", "last"])
    p.add_argument("--hidden-dim", dest="hidden_dim", type=int)
    p.add_argument("--num-layers", dest="num_layers", type=int)
    p.add_argument("--dropout", type=float)
    p.add_argument("--emb-path", dest="emb_path")
    p.add_argument("--freeze-embeddings", dest="freeze_embeddings", action="store_true", default=None)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)
    args = vars(p.parse_args())
    path = args.pop("config")
    cfg = load_cfg(args, "bilstm", DEFAULTS, path)
    # models.bilstm.{epochs, early_stopping_patience} trong config.yaml ưu tiên hơn training.* chung
    # (BiLSTM cần nhiều epoch hơn PhoBERT); tham số dòng lệnh vẫn ưu tiên cao nhất.
    if Path(path).exists():
        y = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        sec = (y.get("models", {}) or {}).get("bilstm", {}) or {}
        for key, dst in (("epochs", "epochs"), ("early_stopping_patience", "patience")):
            if key in sec and args.get(dst) is None:
                cfg[dst] = sec[key]
    run(cfg, path)


if __name__ == "__main__":
    main()
