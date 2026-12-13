# Phân Tích Cảm Xúc Văn Bản Tiếng Việt (UIT-VSFC)

**Bài tập lớn Học sâu — Nhóm 18 — Đề tài 06**

[![Report](https://img.shields.io/badge/Báo_cáo-BaoCao__Nhom18__DeTai06.md-blue)](report/BaoCao_Nhom18_DeTai06.md)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-HQH56/phobert--base--v2--vsfc-yellow)](https://huggingface.co/HQH56/phobert-base-v2-vsfc)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](#7-hướng-dẫn-cài-đặt--tái-lập-kết-quả)
[![Framework](https://img.shields.io/badge/PyTorch_|_Transformers_|_Gradio-orange)](#7-hướng-dẫn-cài-đặt--tái-lập-kết-quả)

Xây dựng và đối sánh có hệ thống **ba thế hệ mô hình** phân loại cảm xúc tiếng Việt 3 lớp (`Negative`, `Neutral`, `Positive`) trên bộ phản hồi sinh viên **UIT-VSFC**: **TF-IDF + Logistic Regression**, **BiLSTM + PhoW2V (Attention Pooling)** và **PhoBERT-base-v2** tinh chỉnh; đồng thời thực hiện hai nghiên cứu cắt bỏ (**Ablation 1: Tách từ vs. Âm tiết**, **Ablation 2: Có dấu vs. Không dấu**), mở rộng **ABSA đa nhiệm theo chủ đề**, **phân tích lỗi định lượng/định tính** và đóng gói **demo web Gradio**.

---

## 1. Tổng Quan & Điểm Nổi Bật

- **So sánh công bằng trên một nguồn dữ liệu duy nhất (*Single Source of Truth*):** Cả ba mô hình sử dụng chung bộ dữ liệu `data/processed/{train,val,test}.csv`, cùng cơ chế cân bằng lớp `w_c = N / (K · N_c)` tính trên tập Train, và cùng tiêu chí chọn mô hình theo **Macro-F1** trên Validation.
- **Đánh giá chuyên sâu ảnh hưởng tiền xử lý tiếng Việt:** Thử nghiệm đầy đủ **Ablation 1 (Word vs. Syllable)** và **Ablation 2 (Có dấu vs. Không dấu)** trên cả ba nhánh mô hình (với BiLSTM & PhoBERT chạy đa seed `42, 43, 44`).
- **Mở rộng Aspect-Based Sentiment Analysis (ABSA):** Kiến trúc PhoBERT đa nhiệm gồm 1 encoder dùng chung và 4 đầu phân loại dự đoán đồng thời cặp `(Chủ đề, Cảm xúc)` trên UIT-VSFC (kèm script chuẩn bị sẵn cho chế độ đa khía cạnh **UIT-ViSFD**).
- **Demo web trực quan ([app.py](app.py)):** Giao diện Gradio hỗ trợ **so sánh song song cả 3 mô hình** trên cùng một câu nhập vào (kèm Tab ABSA riêng) và tự động tải trọng số PhoBERT/ABSA từ HuggingFace Hub nếu máy chưa có checkpoint local.

---

## 2. Thành Viên & Phân Công Công Việc

| Thành viên | Họ và Tên | MSSV | Nhiệm vụ phụ trách chính | Tỉ lệ |
| :--- | :--- | :---: | :--- | :---: |
| **Thành viên 1** | **Nguyễn Tiến Dũng** | `24022301` | • Xây dựng pipeline tiền xử lý ([cleaner.py](src/preprocessing/cleaner.py)), từ điển Teencode/Emoji.<br>• Chuẩn hóa và xuất bộ dữ liệu dùng chung (`train.csv`, `val.csv`, `test.csv`) & EDA ([01_eda.ipynb](notebooks/01_eda.ipynb)).<br>• Cài đặt và huấn luyện Baseline **TF-IDF + Logistic Regression** ([baseline_lr.py](src/models/baseline_lr.py)).<br>• Phụ trách thí nghiệm **Ablation 2: Văn bản không dấu**. | 33.3% |
| **Thành viên 2** | **Hoàng Quốc Hùng** | `24022343` | • Xây dựng Vocabulary và nạp Pretrained **PhoW2V** (300 chiều).<br>• Cài đặt **BiLSTM** với Masking, Attention/Mean/Max/Last pooling ([bilstm.py](src/models/bilstm.py)).<br>• Phụ trách thí nghiệm **Ablation 1: Tách từ vs. Âm tiết** trên cả 3 mô hình.<br>• Xây dựng CLI tổng hợp ([train.py](train.py), [evaluate.py](evaluate.py)) và script xuất mô hình lên Hub ([deploy/](deploy/)). | 33.3% |
| **Thành viên 3** | **Nguyễn Duy Hưng** | `24022349` | • Fine-tuning **PhoBERT (`vinai/phobert-base-v2`)** và quản lý log W&B ([phobert.py](src/models/phobert.py)).<br>• Cài đặt mở rộng **ABSA đa nhiệm** ([absa_model.py](src/models/absa_model.py)).<br>• Thực hiện **Phân tích lỗi** trên câu mỉa mai, hai vế đối lập, nhiễu nhãn ([error_analysis.py](src/utils/error_analysis.py), [02_error_analysis.ipynb](notebooks/02_error_analysis.ipynb)) & Demo **Gradio** ([app.py](app.py)). | 33.3% |

---

## 3. Dữ Liệu & Quy Trình Tiền Xử Lý

### 3.1. Bộ dữ liệu UIT-VSFC (`tridm/UIT-VSFC`)
Dữ liệu phản hồi sinh viên gồm 16.175 câu thuộc 4 chủ đề (`lecturer`, `program`, `facility`, `others`), bị mất cân bằng nặng ở lớp **Trung tính (4,0% tập Train)**:

| Tập | Số câu | Tiêu cực (`0`) | Trung tính (`1`) | Tích cực (`2`) |
| :--- | ---: | ---: | ---: | ---: |
| **Train** | 11.426 | 5.325 (46,6%) | 458 (**4,0%**) | 5.643 (49,4%) |
| **Validation** | 1.583 | 705 (44,5%) | 73 (4,6%) | 805 (50,9%) |
| **Test** | 3.166 | 1.409 (44,5%) | 167 (5,3%) | 1.590 (50,2%) |

- **Trọng số cân bằng lớp tính trên Train:** $\mathbf{w} = (0{,}715;\ 8{,}316;\ 0{,}675)$ cho `(Negative, Neutral, Positive)`.
- **Độ dài câu (tập Train):** Trung bình `9,6` từ sau PyVi (`P99 = 39`, `Max = 114`); cấu hình `max_length=100` (BiLSTM) và `128` subword (PhoBERT) bao phủ ~100% tập dữ liệu.

### 3.2. Năm phiên bản văn bản chuẩn hóa (`data/processed/*.csv`)
Pipeline [cleaner.py](src/preprocessing/cleaner.py) thực hiện tuần tự: *Chuẩn hóa Unicode NFC → Xóa URL/HTML → Thay Emoji/mã biểu tượng VSFC (`tích_cực`/`tiêu_cực`) → Chuẩn hóa Teencode → (Viết thường) → Xóa ký tự đặc biệt → Tách từ PyVi → Bỏ dấu thanh & `đ → d` (sau tách từ)*.

| Cột CSV | Viết thường | Giữ dấu câu | Tách từ PyVi | Dấu thanh | Dùng cho |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `raw_text` | – | Có | Không | Có | Hiển thị & phân tích lỗi |
| `clean_word_nopunct` | Có | Không | Có | Có | **TF-IDF + LR**, **BiLSTM + PhoW2V** |
| `clean_word_keep_punct` | Không | Có (`!?,.;:`) | Có | Có | **PhoBERT**, **ABSA** |
| `clean_syllable` | Có | Không | **Không** | Có | **Ablation 1** (Âm tiết) |
| `clean_no_accent` | Có | Không | Có | **Bỏ dấu** | **Ablation 2** (Không dấu) |

---

## 4. Kết Quả Thực Nghiệm Chính

*(Toàn bộ số liệu trên tập Test UIT-VSFC — 3.166 mẫu; BiLSTM và mô hình PhoBERT chính báo cáo trung bình ± độ lệch chuẩn qua 3 seed `42, 43, 44`. Chi tiết xem tại [BaoCao_Nhom18_DeTai06.md](report/BaoCao_Nhom18_DeTai06.md).)*

### 4.1. So sánh 3 nhánh mô hình (%)

| Mô hình | Accuracy | Macro-P | Macro-R | **Macro-F1** | F1-Neu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** *(Baseline)* | 86,92 | 71,20 | 74,37 | 72,29 | 36,01 |
| **BiLSTM + PhoW2V (Attention)** | 88,39 ± 0,65 | 73,98 ± 0,74 | 77,00 ± 1,79 | 75,08 ± 0,59 | 42,49 ± 2,46 |
| **PhoBERT-base-v2** | **93,89 ± 0,11** | **85,68 ± 0,52** | **82,65 ± 1,96** | **83,94 ± 1,10** | **60,67 ± 3,38** |

### 4.2. Nghiên cứu cắt bỏ (Ablation Studies — Test Macro-F1 %)

| Mô hình | Ablation 1: Tách từ → Âm tiết | $\Delta F_1$ | Ablation 2: Có dấu → Không dấu | $\Delta F_1$ |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + LR** | 72,29 → 71,85 | −0,44 | 72,29 → 71,84 | −0,45 |
| **BiLSTM + PhoW2V** | 75,08 → 75,23 | +0,15 | 75,08 → 73,72 | −1,36 |
| **PhoBERT** | 82,66 → 82,10 | −0,55 | 82,66 → 77,21 | **−5,44** |

- **Ablation 1:** Chênh lệch dưới 0,6 điểm trên cả 3 mô hình do câu phản hồi ngắn và từ ghép 2 âm tiết phổ biến đã được bigram / LSTM / BPE nắm bắt tốt.
- **Ablation 2:** Mô hình càng phụ thuộc tri thức tiền huấn luyện có dấu thì càng suy giảm mạnh khi mất dấu (PhoBERT giảm 5,44 điểm, riêng lớp Trung tính giảm 10,2 điểm F1).

### 4.3. Mở rộng ABSA đa nhiệm & Phân tích lỗi
- **ABSA theo 4 chủ đề UIT-VSFC (Test):** Pair-F1 **83,13%**, Accuracy chủ đề **87,87%**, Macro-F1 chủ đề **79,08%**, Macro-F1 cảm xúc **81,22%**.
- **Phân tích lỗi:** Lớp Trung tính (4%) và câu hai vế khen–chê đối lập (tỉ lệ lỗi cao gấp 1,9–2,5 lần câu đơn) là hai thách thức lớn nhất; ngoài ra tập Test tồn tại một phần nhiễu nhãn gốc ở các ca tự tin cao.

![Confusion matrix chuẩn hóa theo hàng của ba mô hình](report/figures/confusion_matrices.png)

---

## 5. Cấu Trúc Thư Mục

```text
dl-nhom18-team_nghien-vietnamese-sentiment-analysis/
├── configs/
│   └── config.yaml                          # Siêu tham số và đường dẫn chuẩn
├── data/
│   ├── download_data.py                     # Tải UIT-VSFC thô từ HuggingFace
│   ├── prepare_dataset.py                   # Xuất 5 cột văn bản chuẩn vào data/processed/
│   ├── prepare_absa_dataset.py              # Script chuẩn bị dữ liệu đa khía cạnh UIT-ViSFD
│   ├── teencode_dict.json                   # Từ điển teencode (65 mục)
│   ├── emoji_dict.json                      # Từ điển emoji & mã biểu tượng VSFC
│   ├── raw/                                 # Dữ liệu thô (gitignored)
│   ├── processed/                           # train.csv, val.csv, test.csv chuẩn (gitignored)
│   └── embeddings/                          # Pretrained PhoW2V 300d (gitignored)
├── deploy/
│   ├── export_model.py                      # Đóng gói PhoBERT & ABSA sang safetensors
│   └── push_to_hub.py                       # Đẩy trọng số lên HuggingFace Hub
├── logs/                                    # Kết quả *_metrics.json (tracked) & *_test_preds.csv (gitignored)
├── models/checkpoints/                      # Trọng số .pkl / .pt / .vocab.json (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                         # Khám phá dữ liệu & thống kê phân bố
│   ├── 02_error_analysis.ipynb              # So sánh confusion matrix & lọc ca lỗi
│   ├── 03_bilstm_colab.ipynb                # Notebook chạy BiLSTM & PhoBERT Ablation 1 trên Colab
│   └── 04_phobert_absa_noaccent_colab.ipynb # Notebook chạy PhoBERT multi-seed, ABSA, Ablation 2
├── report/
│   ├── BaoCao_Nhom18_DeTai06.md             # Báo cáo tổng hợp cuối kỳ
│   ├── figures/confusion_matrices.png       # Hình Confusion Matrix
│   ├── tv2_bilstm_ablation1.tex             # Tài liệu LaTeX phần BiLSTM & Ablation 1
│   └── tv2_references.bib                   # Tài liệu tham khảo BibTeX
├── src/
│   ├── preprocessing/cleaner.py             # Bộ làm sạch và tách từ PyVi
│   ├── models/
│   │   ├── baseline_lr.py                   # Nhánh 1: TF-IDF + Logistic Regression
│   │   ├── bilstm.py                        # Nhánh 2: BiLSTM + PhoW2V + Attention Pooling
│   │   ├── phobert.py                       # Nhánh 3: PhoBERT-base-v2
│   │   └── absa_model.py                    # Mở rộng: PhoBERT ABSA đa nhiệm
│   └── utils/
│       ├── seed.py                          # Cố định seed (seed=42)
│       ├── metrics.py                       # Accuracy, Macro-P/R/F1 & xuất CSV
│       ├── sentiment_utils.py               # Class weights, pair metrics & ABSA helpers
│       ├── error_analysis.py                # Heuristic gắn cờ đối lập, mỉa mai, không dấu
│       └── logger.py                        # Logger file/console & W&B
├── app.py                                   # Demo web Gradio (so sánh 3 mô hình + ABSA)
├── train.py                                 # CLI huấn luyện chung (hỗ trợ --seeds)
├── evaluate.py                              # Tổng hợp toàn bộ bảng kết quả & xuất LaTeX
├── GUIDELINES.md                            # Quy ước kỹ thuật & quy trình Git của nhóm
└── requirements.txt                         # Danh sách thư viện
```

---

## 6. Chạy Demo Web Gradio ([app.py](app.py))

Giao diện gồm **2 tab**:
1. **So sánh 3 mô hình (Cảm xúc 3 lớp):** Hiển thị đồng thời phân phối xác suất của **TF-IDF + LR**, **BiLSTM + PhoW2V** và **PhoBERT-base-v2**, kèm bảng tổng hợp và chuỗi văn bản sau tiền xử lý.
2. **Theo chủ đề (ABSA):** Trả về cặp `(Chủ đề / khía cạnh, Cảm xúc, Độ tin cậy)`.

```bash
# Chạy demo trên máy (tự tải PhoBERT & ABSA từ HuggingFace Hub HQH56/phobert-base-v2-vsfc)
python app.py

# Mở thêm link công khai tạm thời *.gradio.live khi thuyết trình
python app.py --share

# Nếu muốn chỉ định checkpoint local cụ thể (vd. kèm BiLSTM):
python app.py --lr-ckpt models/checkpoints/baseline_tfidf_word.pkl --bilstm-ckpt models/checkpoints/bilstm.pt
```

> **Lưu ý:** Nếu máy chưa có `bilstm.pt` + `bilstm.vocab.json`, app vẫn chạy bình thường với TF-IDF + LR và PhoBERT/ABSA (cột BiLSTM hiển thị trạng thái chưa có checkpoint). Có thể lấy 2 file đó từ thành viên chạy BiLSTM hoặc tự huấn luyện nhanh bản không cần tải PhoW2V bằng `python train.py --model bilstm --no-pretrained --tag demo`.

---

## 7. Hướng Dẫn Cài Đặt & Tái Lập Kết Quả

### 7.1. Cài đặt môi trường
```bash
git clone https://github.com/dungxnguyen666/dl-nhom18-team_nghien-vietnamese-sentiment-analysis.git
cd dl-nhom18-team_nghien-vietnamese-sentiment-analysis
pip install -r requirements.txt
```

### 7.2. Chuẩn bị dữ liệu & Huấn luyện lại các mô hình
```bash
# 1. Tạo dữ liệu chuẩn 5 phiên bản văn bản (data/processed/{train,val,test}.csv)
python data/prepare_dataset.py

# 2. Nhánh 1: Baseline TF-IDF + Logistic Regression (3 chế độ)
python train.py --model lr --text-mode word
python train.py --model lr --text-mode syllable
python train.py --model lr --text-mode no_accent

# 3. Nhánh 2: BiLSTM (đặt word2vec_vi_words_300dims.txt vào data/embeddings/, hoặc dùng --no-pretrained)
python train.py --model bilstm --seeds 42 43 44
python train.py --model bilstm --text-col clean_syllable --tag syllable --seeds 42 43 44
python train.py --model bilstm --text-col clean_no_accent --tag noaccent --seeds 42 43 44
python train.py --model bilstm --pooling mean --tag pool_mean
python train.py --model bilstm --no-pretrained --tag random --seeds 42 43 44

# 4. Nhánh 3: PhoBERT-base-v2 & ABSA (cần GPU; đăng nhập HF nếu tải trực tiếp repo gated vinai/phobert-base-v2)
hf auth login
python train.py --model phobert --seeds 42 43 44
python train.py --model phobert --text-col clean_syllable --tag syllable
python train.py --model phobert --text-col clean_no_accent --tag noaccent
python train.py --model absa

# 5. Tổng hợp toàn bộ bảng kết quả & xuất mã LaTeX từ logs/
python evaluate.py --latex --all
```

*(Chi tiết quy chuẩn làm việc nhóm và commit xem tại [GUIDELINES.md](GUIDELINES.md).)*

---

## 8. Tài Liệu Tham Khảo Chính

- **UIT-VSFC:** Nguyen, K. V. et al. (2018). *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*. KSE 2018.
- **UIT-ViSFD:** Luc Phan, L. et al. (2021). *SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence*. KSEM 2021.
- **PhoBERT & PhoW2V:** Nguyen, D. Q. & Nguyen, A. T. (2020). *PhoBERT: Pre-trained Language Models for Vietnamese*. Findings of EMNLP 2020.
- **BiLSTM + Attention:** Graves, A. & Schmidhuber, J. (2005); Bahdanau, D. et al. (2015).
