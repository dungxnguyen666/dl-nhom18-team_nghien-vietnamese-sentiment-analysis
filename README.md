# Phân Tích Cảm Xúc Văn Bản Tiếng Việt (UIT-VSFC & UIT-ViSFD)

**Bài tập lớn Học sâu — Nhóm 18 — Đề tài 06**

[![Report](https://img.shields.io/badge/Báo_cáo-BaoCao__Nhom18__DeTai06.md-blue)](report/BaoCao_Nhom18_DeTai06.md)
[![Google Drive Checkpoints](https://img.shields.io/badge/Google_Drive-Checkpoints-green?logo=googledrive)](https://drive.google.com/drive/folders/1A2HNSZ_C8g4Vp78ZtkMMfz0Gywf_ZTEL?usp=sharing)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-HQH56/phobert--base--v2--vsfc-yellow)](https://huggingface.co/HQH56/phobert-base-v2-vsfc)
[![W&B](https://img.shields.io/badge/Weights_&_Biases-dl--nhom18--topic6-black)](https://wandb.ai/duyhungwp-kh-ng-c-/dl-nhom18-topic6-sentiment)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](#7-hướng-dẫn-cài-đặt--tái-lập-kết-quả)
[![Framework](https://img.shields.io/badge/PyTorch_|_Transformers_|_Gradio-orange)](#7-hướng-dẫn-cài-đặt--tái-lập-kết-quả)

Xây dựng và đối sánh có hệ thống **ba thế hệ mô hình** phân loại cảm xúc tiếng Việt 3 lớp (`Negative`, `Neutral`, `Positive`) trên bộ phản hồi sinh viên **UIT-VSFC**: **TF-IDF + Logistic Regression**, **BiLSTM + PhoW2V (Attention Pooling)** và **PhoBERT-base-v2** tinh chỉnh; thực hiện hai nghiên cứu cắt bỏ (**Ablation 1: Tách từ vs. Âm tiết**, **Ablation 2: Có dấu vs. Không dấu**) và **Stress-test độ bền** (Teencode nặng chuẩn ViLexNorm & Mỉa mai); nâng cấp mở rộng **ABSA Đa nhiệm (Multi-Task Aspect-Specific Attention)** thực nghiệm trên **cả UIT-VSFC lẫn bộ đa khía cạnh thật UIT-ViSFD (10 khía cạnh)**; **phân tích lỗi định lượng/định tính** và đóng gói **demo web Gradio**.

- **Kho trọng số (Google Drive chung cho cả nhóm — khuyến nghị):** https://drive.google.com/drive/folders/1A2HNSZ_C8g4Vp78ZtkMMfz0Gywf_ZTEL?usp=sharing
- **Log huấn luyện W&B:** https://wandb.ai/duyhungwp-kh-ng-c-/dl-nhom18-topic6-sentiment

---

## 1. Tổng Quan & Điểm Nổi Bật

- **So sánh công bằng trên một nguồn dữ liệu duy nhất (*Single Source of Truth*):** Cả ba mô hình phân loại 3 lớp dùng chung bộ `data/processed/{train,val,test}.csv`, cùng cơ chế cân bằng lớp `w_c = N / (K · N_c)` tính trên tập Train, và cùng tiêu chí chọn mô hình theo **Macro-F1** trên Validation.
- **Đánh giá chuyên sâu ảnh hưởng tiền xử lý tiếng Việt:** Thực hiện đầy đủ **Ablation 1 (Word vs. Syllable)** và **Ablation 2 (Có dấu vs. Không dấu)** trên cả ba nhánh mô hình (BiLSTM & PhoBERT chạy đa seed `42, 43, 44`).
- **Mở rộng ABSA Đa nhiệm thực sự (`PhoBERTABSAMultiTask`):**
  - Trang bị **Aspect-Specific Attention** ($N$ vector query học được giúp từng khía cạnh tự chú ý vào đúng vế câu liên quan và trích xuất từ khóa giải thích), kết hợp **Gated Residual Fusion** với `<s>` và học đồng thời 3 tác vụ (**Aspect Polarity Focal CE** + **Aspect Detection BCE** + **Global Sentiment**).
  - Đánh giá đối sánh v1 vs. v2 trên **UIT-VSFC** (giúp Mean Macro-F1 tăng **+6,00 điểm**) và huấn luyện/đánh giá thực tế trên bộ đa khía cạnh **UIT-ViSFD** (`10` khía cạnh điện thoại, trung bình `3,02` khía cạnh/câu, đạt **Pair-F1 79,43%** và **Detect-F1 89,89%**).
- **Demo web trực quan ([app.py](app.py)):** Hỗ trợ **so sánh song song cả 3 mô hình** trên cùng một câu nhập vào và **Tab ABSA đa khía cạnh** hiển thị đồng thời nhiều `(Chủ đề/Khía cạnh, Cảm xúc, Độ tin cậy, Từ khóa Attention)` cho cả UIT-VSFC và UIT-ViSFD.

---

## 2. Thành Viên & Phân Công Công Việc

| Thành viên | Họ và Tên | MSSV | Nhiệm vụ phụ trách chính | Tỉ lệ |
| :--- | :--- | :---: | :--- | :---: |
| **Thành viên 1** | **Nguyễn Tiến Dũng** | `24022301` | • Xây dựng pipeline tiền xử lý ([cleaner.py](src/preprocessing/cleaner.py)), bộ từ điển **ViLexNorm (1.602 mục teencode đơn nghĩa)** & **59 mục Emoji** ([build_teencode_dict.py](data/build_teencode_dict.py)).<br>• Chuẩn hóa và xuất bộ dữ liệu dùng chung (`train.csv`, `val.csv`, `test.csv`) & EDA ([01_eda.ipynb](notebooks/01_eda.ipynb)).<br>• Cài đặt và huấn luyện Baseline **TF-IDF + Logistic Regression** ([baseline_lr.py](src/models/baseline_lr.py)).<br>• Phụ trách **Ablation 2 (Không dấu)** và **Stress-test độ bền** (Teencode nặng & Mỉa mai, [stress_test.py](stress_test.py)). | 33,3% |
| **Thành viên 2** | **Hoàng Quốc Hùng** | `24022343` | • Xây dựng Vocabulary và nạp Pretrained **PhoW2V** (300 chiều).<br>• Cài đặt **BiLSTM** với Masking, Attention/Mean/Max/Last pooling ([bilstm.py](src/models/bilstm.py)).<br>• Phụ trách thí nghiệm **Ablation 1: Tách từ vs. Âm tiết** trên cả 3 mô hình.<br>• Xây dựng CLI tổng hợp ([train.py](train.py), [evaluate.py](evaluate.py)) và script xuất mô hình lên Hub ([deploy/](deploy/)). | 33,3% |
| **Thành viên 3** | **Nguyễn Duy Hưng** | `24022349` | • Fine-tuning **PhoBERT (`vinai/phobert-base-v2`)** và quản lý log W&B ([phobert.py](src/models/phobert.py)).<br>• Thiết kế và huấn luyện **ABSA Đa nhiệm v1 & v2 (Aspect Attention)** trên UIT-VSFC & **UIT-ViSFD** ([absa_model.py](src/models/absa_model.py), [prepare_absa_dataset.py](data/prepare_absa_dataset.py)).<br>• Thực hiện **Phân tích lỗi** ([error_analysis.py](src/utils/error_analysis.py), [02_error_analysis.ipynb](notebooks/02_error_analysis.ipynb)) & Demo **Gradio** ([app.py](app.py)). | 33,3% |

---

## 3. Dữ Liệu & Quy Trình Tiền Xử Lý

### 3.1. Bộ dữ liệu chính UIT-VSFC (`tridm/UIT-VSFC`)
Phản hồi sinh viên gồm 16.175 câu thuộc 4 chủ đề (`lecturer`, `program`, `facility`, `others`), mất cân bằng nặng ở lớp **Trung tính (4,0% tập Train)**:

| Tập | Số câu | Tiêu cực (`0`) | Trung tính (`1`) | Tích cực (`2`) |
| :--- | ---: | ---: | ---: | ---: |
| **Train** | 11.426 | 5.325 (46,6%) | 458 (**4,0%**) | 5.643 (49,4%) |
| **Validation** | 1.583 | 705 (44,5%) | 73 (4,6%) | 805 (50,9%) |
| **Test** | 3.166 | 1.409 (44,5%) | 167 (5,3%) | 1.590 (50,2%) |

- **Trọng số cân bằng lớp tính trên Train:** $\mathbf{w} = (0{,}715;\ 8{,}316;\ 0{,}675)$ cho `(Negative, Neutral, Positive)`.
- **Độ dài câu (Train):** Trung bình `9,6` từ sau PyVi (`P99 = 39`); cấu hình `max_length=100` (BiLSTM) và `128` subword (PhoBERT) bao phủ ~100% tập dữ liệu.

### 3.2. Bộ dữ liệu mở rộng ABSA đa khía cạnh UIT-ViSFD (`visolex/ViSFD`)
Bình luận đánh giá điện thoại gồm **11.122 câu** (`Train: 7.786`, `Dev/Val: 1.112`, `Test: 2.224`) gắn nhãn đa khía cạnh trên **10 khía cạnh**: `SCREEN`, `CAMERA`, `FEATURES`, `BATTERY`, `PERFORMANCE`, `STORAGE`, `DESIGN`, `PRICE`, `GENERAL`, `SER&ACC` (mỗi khía cạnh có 4 trạng thái `0: None`, `1: Negative`, `2: Neutral`, `3: Positive`). Trên tập Test, **85,3%** số câu chứa từ 2 khía cạnh trở lên (trung bình `3,02` khía cạnh/câu); khía cạnh hiếm nhất là `STORAGE` (chỉ `1,2%` số câu).

### 3.3. Năm phiên bản văn bản chuẩn hóa (`data/processed/*.csv`)
Pipeline [cleaner.py](src/preprocessing/cleaner.py) mặc định bật `use_json_dicts=True`, nạp tự động **1.602 mục teencode đơn nghĩa (1-to-1)** trích lọc từ **ViLexNorm** (EACL 2024) + 29 quy tắc giải nhập nhằng miền đại học ([build_teencode_dict.py](data/build_teencode_dict.py)) và **59 mục emoji/biểu tượng** (lùi về 35 mục teencode / 20 emoji cốt lõi nếu thiếu file JSON). Các bước thực hiện tuần tự: *Chuẩn hóa Unicode NFC → Xóa URL/HTML → Thay Emoji/mã biểu tượng (`tích_cực`/`tiêu_cực`) → Chuẩn hóa Teencode → (Viết thường) → Xóa ký tự đặc biệt → Tách từ PyVi → Bỏ dấu thanh & `đ → d` (sau tách từ)*. Bộ demo và script UIT-ViSFD dùng chung hàm `clean_word_keep_punct()` để đồng bộ hoàn toàn với lúc huấn luyện.

| Cột CSV | Viết thường | Giữ dấu câu | Tách từ PyVi | Dấu thanh | Dùng cho |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `raw_text` | – | Có | Không | Có | Hiển thị & phân tích lỗi |
| `clean_word_nopunct` | Có | Không | Có | Có | **TF-IDF + LR**, **BiLSTM + PhoW2V** |
| `clean_word_keep_punct` | Không | Có (`!?,.;:`) | Có | Có | **PhoBERT**, **ABSA** |
| `clean_syllable` | Có | Không | **Không** | Có | **Ablation 1** (Âm tiết) |
| `clean_no_accent` | Có | Không | Có | **Bỏ dấu** | **Ablation 2** (Không dấu) |

---

## 4. Kết Quả Thực Nghiệm Chính

*(Chi tiết phân tích xem tại [BaoCao_Nhom18_DeTai06.md](report/BaoCao_Nhom18_DeTai06.md).)*

### 4.1. So sánh 3 nhánh mô hình trên UIT-VSFC Test (3.166 câu, %)

| Mô hình | Accuracy | Macro-P | Macro-R | **Macro-F1** | F1-Neu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** *(Baseline)* | 86,92 | 71,20 | 74,37 | 72,29 | 36,01 |
| **BiLSTM + PhoW2V (Attention)** *(3 seeds)* | 88,39 ± 0,65 | 73,98 ± 0,74 | 77,00 ± 1,79 | 75,08 ± 0,59 | 42,49 ± 2,46 |
| **PhoBERT-base-v2** *(3 seeds)* | **93,89 ± 0,11** | **85,68 ± 0,52** | **82,65 ± 1,96** | **83,94 ± 1,10** | **60,67 ± 3,38** |

### 4.2. Nghiên cứu cắt bỏ (Ablation Studies — Test Macro-F1 %)

| Mô hình | Ablation 1: Tách từ → Âm tiết | $\Delta F_1$ | Ablation 2: Có dấu → Không dấu | $\Delta F_1$ |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + LR** | 72,29 → 71,85 | −0,44 | 72,29 → 71,84 | −0,45 |
| **BiLSTM + PhoW2V** | 75,08 → 75,23 | +0,15 | 75,08 → 73,72 | −1,36 |
| **PhoBERT** | 82,66 → 82,10 | −0,55 | 82,66 → 77,21 | **−5,44** |

### 4.3. Mở rộng ABSA Đa nhiệm (UIT-VSFC & UIT-ViSFD)

1. **Đối sánh ABSA v1 (`<s>`) vs. ABSA Đa nhiệm v2 (`AspectAttention` + 3 tác vụ) trên UIT-VSFC Test:**

| Chỉ số | ABSA v1 | **ABSA Đa nhiệm v2** | Chênh lệch |
| :--- | :---: | :---: | :---: |
| **Pair-F1** *(chủ đề & cảm xúc cùng đúng)* | 83,13 | **83,16** | +0,03 |
| **Accuracy chủ đề** | 87,87 | **88,25** | +0,38 |
| **Macro-F1 cảm xúc** *(từ nhánh ABSA)* | 81,22 | **83,11** | **+1,89** |
| **Mean Macro-F1** *(TB 4 chủ đề × 4 trạng thái)* | 62,78 | **68,78** | **+6,00** |
| **Macro-F1 `facility`** *(chủ đề hiếm 4,3%)* | 57,19 | **75,38** | **+18,19** |
| **Nhánh phụ trợ Global Sentiment** *(Acc / F1)* | – | **93,49 / 82,75** | Tác vụ song song |
| **Benchmark ghép đa khía cạnh (500 câu Test)** | – | **Pair-F1 74,89 / Detect-F1 84,92** | Nhận diện đồng thời |

2. **Đa khía cạnh thật trên bộ UIT-ViSFD Test (2.224 câu, 10 khía cạnh):**
   - **Pair-F1:** **79,43%** (`Precision: 75,83%`, `Recall: 83,40%`) | **Detect-F1:** **89,89%** | **Mean Macro-F1:** **72,58%** | **Exact Match:** `40,42%`.
   - Khía cạnh nổi bật: `CAMERA` (**83,92%**), `PRICE` (**82,05%**), `BATTERY` (`78,71%`), `PERFORMANCE` (`76,69%`), `DESIGN` (`74,20%`); khía cạnh cực hiếm `STORAGE` (chỉ 1,2% mẫu) đạt `51,37%`.

3. **Phân tích lỗi:** Lớp Trung tính (4%) và câu hai vế khen–chê đối lập (tỉ lệ lỗi cao gấp 1,9–2,5 lần câu đơn) là hai điểm nghẽn chính trên UIT-VSFC; ngoài ra tồn tại một phần nhiễu nhãn gốc ở các ca tự tin cao.

### 4.4. Stress-test độ bền: Teencode nặng & Mỉa mai ([stress_test.py](stress_test.py))

1. **Teencode Stress-test (`profile=harsh`, `seed=42`):** Gây nhiễu 34,3% token (`13.670` lượt biến đổi: viết tắt, `124` kéo dài ký tự, `4.742` rớt dấu) trên **3.093 / 3.166** câu Test (`2.553` câu đổi trúng từ cảm xúc). Đo **Macro-F1 (%)** trên toàn bộ tập Test:

| Mô hình | Gốc chuẩn | Tắt chuẩn hóa (`Δ` tụt) | Bật ViLexNorm 1.602 mục (`Δ` cứu lại) | Tụt dư (`residual`) |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + LR** | 72,34 | 54,76 *(−17,57)* | 61,91 *(+7,15)* | −10,42 |
| **BiLSTM + PhoW2V** | 74,45 | 55,43 *(−19,02)* | 62,90 *(+7,46)* | −11,55 |
| **PhoBERT-base-v2** | 83,00 | 74,10 *(**−8,90**)* | 76,32 *(+2,22; +4,17 ở từ cảm xúc)* | **−6,68** |

- **PhoBERT bền nhất** nhờ subword BPE và tri thức web OSCAR; **BiLSTM tụt sâu nhất** (`−21,37` ở nhóm đổi từ cảm xúc) do OOV sụp về `<unk>`. Bộ từ điển tĩnh ViLexNorm (0 lỗi đổi nhầm) cứu hơn `+7,1` điểm F1 cho LR/BiLSTM mà không cần huấn luyện lại; phần tụt dư chủ yếu do kéo dài chữ và rớt dấu.

2. **Mỉa mai Stress-test ([sarcasm_stress_test.csv](data/sarcasm_stress_test.csv), 20 câu: 16 mỉa mai + 4 đối chứng):** Accuracy câu mỉa mai / tổng của `TF-IDF + LR` đạt `75,00% / 70,00%`, `BiLSTM` đạt `62,50% / 55,00%`, `PhoBERT` đạt `56,25% / 60,00%` — cho thấy cả ba mô hình chưa hiểu tốt câu hỏi tu từ/mỉa mai do thiếu mẫu huấn luyện tự nhiên.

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
│   ├── prepare_absa_dataset.py              # Tải/chuẩn hóa dữ liệu đa khía cạnh UIT-ViSFD
│   ├── build_teencode_dict.py               # Lọc từ điển ViLexNorm (EACL 2024) 1-to-1 + miền VSFC
│   ├── teencode_dict.json                   # Từ điển teencode chuẩn hóa (1.602 mục)
│   ├── teencode_dict_meta.json              # Thống kê lọc & whitelist/blacklist/domain overrides
│   ├── emoji_dict.json                      # Từ điển emoji & mã biểu tượng VSFC (59 mục)
│   ├── sarcasm_stress_test.csv              # Bộ kiểm thử mỉa mai (16 câu mỉa mai + 4 đối chứng)
│   ├── raw/                                 # Dữ liệu thô VSFC & ViSFD (gitignored)
│   ├── processed/                           # train/val/test.csv UIT-VSFC (gitignored)
│   ├── processed_absa/                      # train/val/test.csv UIT-ViSFD (gitignored)
│   └── embeddings/                          # Pretrained PhoW2V 300d (gitignored)
├── deploy/
│   ├── export_model.py                      # Đóng gói PhoBERT & ABSA sang safetensors
│   └── push_to_hub.py                       # Đẩy trọng số lên HuggingFace Hub
├── logs/                                    # *_metrics.json (tracked) & *_test_preds.csv (gitignored)
├── models/checkpoints/                      # Trọng số .pkl / .pt / .vocab.json (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                         # Khám phá dữ liệu & thống kê phân bố
│   ├── 02_error_analysis.ipynb              # So sánh confusion matrix & lọc ca lỗi
│   ├── 03_bilstm_colab.ipynb                # Notebook chạy BiLSTM & PhoBERT Ablation 1 trên Colab
│   └── 04_phobert_absa_noaccent_colab.ipynb # Notebook chạy PhoBERT multi-seed, ABSA, Ablation 2
├── report/
│   ├── BaoCao_Nhom18_DeTai06.md             # Báo cáo tổng hợp (Markdown)
│   ├── BaoCao_Nhom18_DeTai06.tex             # Báo cáo LaTeX chuẩn ACL (XeLaTeX)
│   ├── references.bib                       # Danh mục tài liệu tham khảo BibTeX
│   └── figures/                             # Hình Confusion Matrix, W&B curves & sơ đồ kiến trúc
├── src/
│   ├── preprocessing/cleaner.py             # Bộ làm sạch, clean_word_keep_punct & tách từ PyVi
│   ├── models/
│   │   ├── baseline_lr.py                   # Nhánh 1: TF-IDF + Logistic Regression
│   │   ├── bilstm.py                        # Nhánh 2: BiLSTM + PhoW2V + Attention Pooling
│   │   ├── phobert.py                       # Nhánh 3: PhoBERT-base-v2
│   │   └── absa_model.py                    # Mở rộng: PhoBERT ABSA đa nhiệm (v1 & v2)
│   └── utils/
│       ├── seed.py                          # Cố định seed (seed=42)
│       ├── metrics.py                       # Accuracy, Macro-P/R/F1 & xuất CSV
│       ├── sentiment_utils.py               # Class weights, decode_multi, attention keywords
│       ├── error_analysis.py                # Heuristic gắn cờ đối lập, mỉa mai, không dấu
│       └── logger.py                        # Logger file/console & W&B
├── app.py                                   # Demo web Gradio (so sánh 3 mô hình + ABSA đa khía cạnh)
├── stress_test.py                           # Stress-test độ bền với Teencode nặng & Mỉa mai
├── train.py                                 # CLI huấn luyện chung (hỗ trợ --seeds)
├── evaluate.py                              # Tổng hợp toàn bộ bảng kết quả & xuất LaTeX
├── GUIDELINES.md                            # Quy ước kỹ thuật & quy trình Git của nhóm
└── requirements.txt                         # Danh sách thư viện
```

---

## 6. Chạy Demo Web Gradio ([app.py](app.py))

Giao diện gồm **2 tab**:
1. **So sánh 3 mô hình (Cảm xúc 3 lớp):** Hiển thị đồng thời xác suất của **TF-IDF + LR**, **BiLSTM + PhoW2V** và **PhoBERT-base-v2**, kèm bảng tổng hợp và văn bản sau tiền xử lý.
2. **Theo chủ đề / khía cạnh (ABSA):** Trả về **nhiều khía cạnh đồng thời** (`Chủ đề/Khía cạnh`, `Cảm xúc`, `Độ tin cậy`, `Từ khóa nổi bật Attention`).

```powershell
# 1. Chạy demo mặc định (tự ưu tiên absa_multitask.pt trên UIT-VSFC nếu có, fallback Hub nếu thiếu local)
python app.py

# 2. Chạy demo với mô hình ABSA đa khía cạnh thật UIT-ViSFD (10 khía cạnh điện thoại)
python app.py --absa-ckpt models/checkpoints/absa_visfd.pt

# 3. Tạo link công khai tạm thời *.gradio.live khi thuyết trình
python app.py --share
```

> **Lưu ý:**
> - **Tải sẵn trọng số (khuyến nghị nếu không muốn train lại):** Tải toàn bộ thư mục checkpoint (`baseline_tfidf_word.pkl`, `bilstm.pt`, `bilstm.vocab.json`, `phobert.pt`, `absa.pt`, `absa_multitask.pt`, `absa_visfd.pt`) tại **[Google Drive Checkpoints](https://drive.google.com/drive/folders/1A2HNSZ_C8g4Vp78ZtkMMfz0Gywf_ZTEL?usp=sharing)** và đặt vào thư mục `models/checkpoints/`.
> - Nếu máy đã có sẵn checkpoint local và muốn load offline nhanh (tránh gọi kiểm tra mạng tới HuggingFace), đặt trước `$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"` trong PowerShell.
> - Nếu máy chưa có `bilstm.pt` + `bilstm.vocab.json`, app vẫn chạy bình thường với TF-IDF + LR và PhoBERT/ABSA.

---

## 7. Hướng Dẫn Cài Đặt & Tái Lập Kết Quả

### 7.1. Cài đặt môi trường
```bash
git clone -b result https://github.com/dungxnguyen666/dl-nhom18-team_nghien-vietnamese-sentiment-analysis.git
cd dl-nhom18-team_nghien-vietnamese-sentiment-analysis
pip install -r requirements.txt
```
> **Lưu ý GPU trên Windows:** Lệnh `pip install -r requirements.txt` có thể cài `torch` bản CPU. Để bật GPU NVIDIA, cài lại PyTorch CUDA từ index chính thức của PyTorch (vd. `--index-url https://download.pytorch.org/whl/cu128` hoặc `cu130`). Với GPU 4GB VRAM (như RTX 3050 Laptop), thêm `--batch-size 16` khi train PhoBERT/ABSA để tránh tràn bộ nhớ.

### 7.2. Chuẩn bị dữ liệu, Huấn luyện & Đánh giá
```bash
# 1. Tạo dữ liệu chuẩn UIT-VSFC (data/processed/{train,val,test}.csv)
python data/prepare_dataset.py

# 2. Chuẩn bị dữ liệu đa khía cạnh UIT-ViSFD (data/processed_absa/{train,val,test}.csv)
python data/prepare_absa_dataset.py --from-hf visolex/ViSFD

# 3. Nhánh 1: Baseline TF-IDF + Logistic Regression (3 chế độ)
python train.py --model lr --text-mode word
python train.py --model lr --text-mode syllable
python train.py --model lr --text-mode no_accent

# 4. Nhánh 2: BiLSTM (đặt word2vec_vi_words_300dims.txt vào data/embeddings/, hoặc dùng --no-pretrained)
python train.py --model bilstm --seeds 42 43 44
python train.py --model bilstm --text-col clean_syllable --tag syllable --seeds 42 43 44
python train.py --model bilstm --text-col clean_no_accent --tag noaccent --seeds 42 43 44
python train.py --model bilstm --pooling mean --tag pool_mean
python train.py --model bilstm --no-pretrained --tag random --seeds 42 43 44

# 5. Nhánh 3: PhoBERT-base-v2 (cần GPU; đăng nhập HF nếu tải trực tiếp repo gated vinai/phobert-base-v2)
hf auth login
python train.py --model phobert --seeds 42 43 44
python train.py --model phobert --text-col clean_syllable --tag syllable
python train.py --model phobert --text-col clean_no_accent --tag noaccent

# 6. Mở rộng ABSA Đa nhiệm (v1 baseline, v2 trên UIT-VSFC và v2 trên UIT-ViSFD)
python -m src.models.absa_model --arch cls
python -m src.models.absa_model --arch multitask --tag multitask --batch-size 16
python -m src.models.absa_model --mode visfd --arch multitask --tag visfd --batch-size 16 --lambda-sent 0.0

# 7. Tổng hợp toàn bộ bảng kết quả & xuất mã LaTeX từ logs/
python evaluate.py --latex --all

# 8. Chạy stress-test độ bền (Teencode ViLexNorm & Mỉa mai)
python stress_test.py
```

*(Chi tiết quy chuẩn làm việc nhóm và commit xem tại [GUIDELINES.md](GUIDELINES.md).)*

---

## 8. Tài Liệu Tham Khảo Chính

- **UIT-VSFC:** Nguyen, K. V. et al. (2018). *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*. KSE 2018.
- **UIT-ViSFD:** Luc Phan, L. et al. (2021). *SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence*. KSEM 2021.
- **PhoBERT & PhoW2V:** Nguyen, D. Q. & Nguyen, A. T. (2020). *PhoBERT: Pre-trained Language Models for Vietnamese*. Findings of EMNLP 2020.
- **ViLexNorm & ViSoLex:** Nguyen, T.-N., Le, T.-P. & Nguyen, K. V. (2024). *ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text* (EACL 2024); Nguyen, A. T.-H., Nguyen, D. H. & Nguyen, K. V. (2025). *ViSoLex* (COLING 2025).
- **BiLSTM + Attention:** Graves, A. & Schmidhuber, J. (2005); Bahdanau, D. et al. (2015).
