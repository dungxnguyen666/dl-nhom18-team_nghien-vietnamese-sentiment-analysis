# Phân tích cảm xúc văn bản tiếng Việt: So sánh TF-IDF, BiLSTM, PhoBERT và mở rộng ABSA đa nhiệm

**Bài tập lớn Học sâu – Nhóm 18 – Đề tài 06**

| Thành viên | Họ và tên | MSSV |
|---|---|---|
| Thành viên 1 | Nguyễn Tiến Dũng | 24022301 |
| Thành viên 2 | Hoàng Quốc Hùng | 24022343 |
| Thành viên 3 | Nguyễn Duy Hưng | 24022349 |

- **Mã nguồn:** https://github.com/dungxnguyen666/dl-nhom18-team_nghien-vietnamese-sentiment-analysis/tree/result
- **Trọng số (Google Drive chung cả nhóm):** https://drive.google.com/drive/folders/1A2HNSZ_C8g4Vp78ZtkMMfz0Gywf_ZTEL?usp=sharing
- **Log huấn luyện W&B:** https://wandb.ai/duyhungwp-kh-ng-c-/dl-nhom18-topic6-sentiment
- **Demo:** Giao diện web Gradio (`app.py`), link công khai `--share` được cung cấp khi trình bày (xem Mục 8).

---

## Tóm tắt

Chúng tôi xây dựng và đối sánh ba mô hình phân loại cảm xúc ba lớp (Tiêu cực, Trung tính, Tích cực) trên bộ phản hồi sinh viên UIT-VSFC: TF-IDF kết hợp hồi quy logistic, BiLSTM với embedding PhoW2V và attention pooling, và PhoBERT-base-v2 tinh chỉnh trên cùng pipeline dữ liệu, cùng trọng số lớp và cùng độ đo. Trên tập kiểm thử UIT-VSFC, PhoBERT đạt Macro-F1 **83,94 ± 1,10**, vượt BiLSTM (75,08 ± 0,59) và TF-IDF (72,29), chủ yếu nhờ cải thiện ở lớp Trung tính vốn chỉ chiếm 4% dữ liệu huấn luyện. Hai thí nghiệm ablation cho thấy tách từ gần như không ảnh hưởng ($|\Delta F_1| < 0{,}6$ điểm), trong khi văn bản không dấu làm PhoBERT giảm 5,44 điểm Macro-F1. Ở phần kiểm thử độ bền (stress-test) với teencode nặng (34,3% token, **3.093** câu biến đổi), PhoBERT bền vững nhất (tụt **−8,90** điểm so với **−19,02** của BiLSTM), còn bộ từ điển chuẩn hóa đơn nghĩa **ViLexNorm (1.602 mục)** giúp phục hồi tới +7,46 điểm F1 mà không cần huấn luyện lại. Ở phần mở rộng phân tích cảm xúc theo khía cạnh (ABSA), chúng tôi đề xuất kiến trúc **PhoBERT Đa nhiệm (`PhoBERTABSAMultiTask`)** tích hợp Aspect-Specific Attention, Gated Residual Fusion và Focal Loss: trên UIT-VSFC giúp **Mean Macro-F1 tăng +6,00 điểm** (62,78 → **68,78%**, riêng chủ đề *facility* tăng +18,19 điểm) và cảm xúc đạt 83,11%; trên bộ đa khía cạnh thực tế **UIT-ViSFD** (10 khía cạnh, trung bình 3,02 khía cạnh/câu), mô hình đạt **Pair-F1 79,43%**, **Detect-F1 89,89%** và **Mean Macro-F1 72,58%**. Cuối cùng, chúng tôi phân tích lỗi định lượng/định tính và đóng gói ứng dụng demo Gradio.

---

## 1. Giới thiệu

Phản hồi của sinh viên và đánh giá sản phẩm tiếng Việt là nguồn dữ liệu quan trọng để cải thiện chất lượng dịch vụ, nhưng khối lượng lớn khiến việc tổng hợp thủ công tốn kém. Với tiếng Việt, bài toán phân tích cảm xúc gặp ba thách thức đặc thù: từ ghép gồm nhiều âm tiết nên cần tách từ; văn bản thực tế thường chứa teencode hoặc thiếu dấu; và dữ liệu thực tế thường mất cân bằng lớp nghiêm trọng (câu trung tính rất hiếm).

**Phát biểu bài toán.** Cho đầu vào là một câu hoặc đoạn bình luận tiếng Việt $x$:
- **Bài toán chính (Polarity Classification):** dự đoán nhãn cảm xúc $y \in \{0\text{: Tiêu cực}, 1\text{: Trung tính}, 2\text{: Tích cực}\}$ kèm vector phân phối xác suất $\mathbf{p} \in \mathbb{R}^3$.
- **Bài toán mở rộng (ABSA — Aspect-Based Sentiment Analysis):** với $N$ chủ đề/khía cạnh xác định trước, dự đoán đồng thời tập các cặp `(Khía cạnh, Cảm xúc)` thông qua $N$ nhánh phân loại 4 trạng thái $\{0\text{: None}, 1\text{: Tiêu cực}, 2\text{: Trung tính}, 3\text{: Tích cực}\}$.

**Đóng góp của báo cáo:**
1. Cài đặt ba mô hình đại diện cho ba thế hệ phương pháp (đặc trưng thưa, mạng hồi quy với embedding tĩnh, mô hình ngôn ngữ tiền huấn luyện) trên **cùng một pipeline dữ liệu**, cùng trọng số lớp và cùng tiêu chí chọn mô hình.
2. Thực hiện hai thí nghiệm ablation trên **cả ba** mô hình (tách từ vs. âm tiết; có dấu vs. không dấu) và **stress-test độ bền** trước teencode nặng (kèm chuẩn hóa từ điển ViLexNorm) và câu mỉa mai.
3. Cài đặt và cải tiến mở rộng **ABSA Đa nhiệm (`PhoBERTABSAMultiTask`)** với Aspect-Specific Attention, đánh giá đối sánh v1 → v2 trên **UIT-VSFC** và thực nghiệm đa khía cạnh thực tế trên **UIT-ViSFD (10 khía cạnh)**.
4. Phân tích lỗi định lượng và định tính, trực quan hóa trọng số attention và đóng gói ứng dụng demo web bằng Gradio.

---

## 2. Các nghiên cứu liên quan

**Dữ liệu.** UIT-VSFC (Nguyen et al., 2018) gồm 16.175 câu phản hồi sinh viên, mỗi câu được gán một nhãn cảm xúc và một nhãn chủ đề. UIT-ViSFD (Luc Phan et al., 2021) gồm 11.122 bình luận đánh giá điện thoại thông minh, gán nhãn đa khía cạnh trên 10 khía cạnh đặc thù, là bộ dữ liệu chuẩn cho bài toán ABSA tiếng Việt.

**Biểu diễn từ và mạng hồi quy.** LSTM (Hochreiter and Schmidhuber, 1997) và BiLSTM (Graves and Schmidhuber, 2005) thường kết hợp với cơ chế attention (Bahdanau et al., 2015) để gộp chuỗi trạng thái ẩn thành vector câu. Với tiếng Việt, PhoW2V (Nguyen et al., 2020a) cung cấp vector Word2Vec 300 chiều ở cả mức từ và âm tiết, huấn luyện trên 20GB văn bản.

**Mô hình ngôn ngữ tiền huấn luyện.** PhoBERT (Nguyen and Nguyen, 2020) là mô hình ngôn ngữ đơn ngữ quy mô lớn đầu tiên cho tiếng Việt theo kiến trúc RoBERTa (Liu et al., 2019), tiền huấn luyện trên văn bản đã tách từ; phiên bản `phobert-base-v2` sử dụng khoảng 140GB văn bản.

**ABSA và học đa nhiệm.** ABSA được chuẩn hóa từ SemEval-2014 (Pontiki et al., 2014). Học đa nhiệm (Caruana, 1997) chia sẻ biểu diễn chung giữa nhiều tác vụ liên quan; ở đây mỗi khía cạnh là một nhánh dự đoán trạng thái dùng chung backbone PhoBERT, kết hợp cơ chế chú ý riêng theo từng khía cạnh.

**Chuẩn hóa văn bản mạng xã hội tiếng Việt.** ViLexNorm (Nguyen et al., 2024) cung cấp bộ ngữ liệu chuẩn hóa từ vựng tiếng Việt mạng xã hội (teencode, viết tắt), còn ViSoLex (Nguyen et al., 2025) mở rộng theo hướng chuẩn hóa dựa trên ngữ cảnh để giải quyết các ca nhập nhằng và kéo dài ký tự.

---

## 3. Dữ liệu và tiền xử lý

### 3.1. Tập dữ liệu chính UIT-VSFC

Chúng tôi sử dụng bản UIT-VSFC trên HuggingFace (`tridm/UIT-VSFC`) giữ nguyên chia tách gốc (Bảng 1). Dữ liệu mất cân bằng nặng ở lớp Trung tính (4,0% tập Train).

**Bảng 1.** Phân bố nhãn cảm xúc trên UIT-VSFC.

| Tập | Số câu | Tiêu cực | Trung tính | Tích cực |
|---|---:|---:|---:|---:|
| Train | 11.426 | 5.325 (46,6%) | 458 (4,0%) | 5.643 (49,4%) |
| Val | 1.583 | 705 (44,5%) | 73 (4,6%) | 805 (50,9%) |
| Test | 3.166 | 1.409 (44,5%) | 167 (5,3%) | 1.590 (50,2%) |

Mỗi câu thuộc một trong bốn chủ đề: giảng viên (*lecturer*, 71,5%), chương trình (*program*, 19,3%), khác (*others*, 4,9%) và cơ sở vật chất (*facility*, 4,3%). Phân bố cảm xúc lệch mạnh theo chủ đề: 95,4% câu về *facility* là Tiêu cực, trong khi câu Trung tính tập trung ở *others* (28,6% so với 2,3% ở *lecturer*). Câu tương đối ngắn: sau tách từ trung bình 9,6 từ (P95 = 24, P99 = 39); mức âm tiết trung bình 12,7 âm tiết (P99 = 48).

### 3.2. Tập dữ liệu đa khía cạnh UIT-ViSFD

Để đánh giá ABSA đa khía cạnh thực sự (một câu nhắc nhiều khía cạnh trái chiều cùng lúc), chúng tôi sử dụng bộ **UIT-ViSFD** (`visolex/ViSFD`, Bảng 2) gồm **11.122** bình luận sản phẩm với **10 khía cạnh**: `SCREEN`, `CAMERA`, `FEATURES`, `BATTERY`, `PERFORMANCE`, `STORAGE`, `DESIGN`, `PRICE`, `GENERAL`, `SER&ACC`.

**Bảng 2.** Thống kê tập dữ liệu đa khía cạnh UIT-ViSFD.

| Tập | Số câu | Câu ≥ 2 khía cạnh | TB khía cạnh/câu | Khía cạnh phổ biến nhất | Khía cạnh hiếm nhất |
|---|---:|---:|---:|---|---|
| Train | 7.786 | ~85% | 3,02 | `GENERAL` (62,5%), `PERFORMANCE` (53,2%) | `STORAGE` (1,2%) |
| Val | 1.112 | ~85% | 2,96 | `GENERAL` (62,0%), `PERFORMANCE` (52,3%) | `STORAGE` (1,3%) |
| Test | 2.224 | 85,3% | 3,02 | `GENERAL` (62,1%), `PERFORMANCE` (52,7%) | `STORAGE` (1,2%) |

### 3.3. Pipeline tiền xử lý

Toàn bộ tiền xử lý nằm trong `src/preprocessing/cleaner.py` và chạy qua `data/prepare_dataset.py` (cho UIT-VSFC) và `data/prepare_absa_dataset.py` (cho UIT-ViSFD): (1) chuẩn hóa Unicode NFC; (2) xóa URL/HTML; (3) thay emoji và mã biểu tượng (59 mục trong `data/emoji_dict.json`, gồm các mã của VSFC như `colonsmile`, `colonsad`) bằng `tích_cực`/`tiêu_cực`; (4) chuẩn hóa teencode — mặc định (`use_json_dicts=True`) nạp từ điển **1.602 mục đơn nghĩa (1-to-1)** trích lọc từ **ViLexNorm** (EACL 2024; 3.506 mục thô → 1.575 mục sạch + 29 ghi đè miền đại học như *gv → giảng viên*, *sv → sinh viên*, *ok → tốt*, bảo đảm 0 lỗi đổi nhầm trên UIT-VSFC) thông qua `data/build_teencode_dict.py`, đồng thời giữ 35 mục cốt lõi làm fallback; (5) viết thường, xóa ký tự đặc biệt (bản cho PhoBERT/ABSA `clean_word_keep_punct` giữ chữ hoa và dấu `. , ! ? ; :`); (6) tách từ PyVi (*giáo trình → giáo_trình*); (7) bỏ dấu thanh và đổi *đ → d* sau khi tách từ để tạo cột không dấu.

**Bảng 3.** Các phiên bản văn bản sau tiền xử lý lưu cố định trong `data/processed/`.

| Cột | Dùng cho | Ví dụ |
|---|---|---|
| `raw_text` | Hiển thị, phân tích lỗi | *thầy nhiệt tình , quan tâm tới sinh viên .* |
| `clean_word_nopunct` | TF-IDF, BiLSTM | *thầy nhiệt_tình quan_tâm tới sinh_viên* |
| `clean_word_keep_punct` | PhoBERT, ABSA (VSFC & ViSFD) | *thầy nhiệt_tình , quan_tâm tới sinh\_viên .* |
| `clean_syllable` | Ablation 1 | *thầy nhiệt tình quan tâm tới sinh viên* |
| `clean_no_accent` | Ablation 2 | *thay nhiet_tinh quan_tam toi sinh_vien* |

---

## 4. Phương pháp

### 4.1. TF-IDF + Logistic Regression (Baseline)
Biểu diễn văn bản bằng TF-IDF unigram và bigram (`max_features=10.000`, `sublinear_tf=True`: $1 + \log \text{tf}$), chỉ fit trên Train để tránh rò rỉ dữ liệu. Bộ phân loại là hồi quy logistic đa lớp ($C = 1$, `class_weight='balanced'`).

### 4.2. BiLSTM với embedding PhoW2V
Từ điển xây trên tập Train với `<pad>=0`, `<unk>=1` (3.734 token mức từ). Ma trận embedding 300 chiều khởi tạo từ PhoW2V (độ phủ 91,3% mức từ, 86,8% mức âm tiết; từ ghép OOV lấy trung bình vector âm tiết thành phần, còn lại khởi tạo $\mathcal{N}(0; 0{,}1^2)$) và tiếp tục cập nhật khi train. Embedding đi qua dropout (0,3) và BiLSTM 2 tầng (`hidden_dim=128`/chiều → $\mathbf{h}_t \in \mathbb{R}^{256}$) dùng masking hai mức (`pack_padded_sequence` ở LSTM và gán $-\infty$ cho `<pad>` trước softmax ở attention cộng):

$$u_t = \mathbf{v}^\top \tanh(\mathbf{W}\mathbf{h}_t + \mathbf{b}),\quad u_t = -\infty \text{ nếu } w_t = \texttt{<pad>},\quad \alpha_t = \operatorname{softmax}_t(u_t),\quad \mathbf{s} = \sum_t \alpha_t \mathbf{h}_t$$

Ngoài attention, chúng tôi cài thêm 3 cơ chế gộp (masked mean, masked max, last hidden state) và thử nghiệm đóng băng / khởi tạo ngẫu nhiên embedding. Mô hình mức từ có ~2,02 triệu tham số.

### 4.3. PhoBERT-base-v2
Tinh chỉnh `vinai/phobert-base-v2` (~135 triệu tham số) trên cột `clean_word_keep_punct`. Vector token `<s>` ở tầng cuối ($\mathbf{h}_{\text{CLS}} \in \mathbb{R}^{768}$) đi qua dropout 0,1 và lớp tuyến tính `Linear(768, 3)` ra phân phối 3 lớp; batch được đệm động, cắt ở `max_length=128`.

### 4.4. Mở rộng: ABSA Đa nhiệm (v1 và cải tiến v2 `PhoBERTABSAMultiTask`)
- **Kiến trúc v1 (`PhoBERTABSA`):** Dùng chung vector `<s>` đưa qua `Linear(768, N*4)` rồi reshape `(B, N, 4)` với hàm mất mát trung bình Cross-Entropy trên $N$ nhánh. Hạn chế của v1 là mọi khía cạnh đọc chung một vector `<s>` nên dễ nhiễu khi câu có 2 vế trái chiều.
- **Kiến trúc v2 (`PhoBERTABSAMultiTask`):** Cải tiến thành hệ thống ABSA đa nhiệm thực sự gồm 3 thành phần mới:
  1. **Aspect-Specific Attention (`AspectAttention`):** Thay vì chỉ dùng `<s>`, giữ toàn bộ chuỗi đầu ra $\mathbf{H} \in \mathbb{R}^{B \times L \times 768}$ và tạo $N$ vector query học được $\mathbf{Q} \in \mathbb{R}^{N \times d}$ ($d=256$). Mỗi khía cạnh $j$ tự tính trọng số chú ý $\boldsymbol{\alpha}_j \in \mathbb{R}^{L}$ lên các token trong câu để trích xuất vector ngữ cảnh riêng $\mathbf{c}_j = \sum_t \alpha_{j,t}\mathbf{h}_t$ (đồng thời trả về từ khóa giải thích cho từng khía cạnh).
  2. **Gated Residual Fusion:** Hòa trộn thích nghi giữa ngữ cảnh riêng $\mathbf{c}_j$ và ngữ cảnh toàn câu $\mathbf{h}_{\text{CLS}}$ qua cổng sigmoid: $\mathbf{g}_j = \sigma(\mathbf{W}_g[\mathbf{c}_j; \mathbf{h}_{\text{CLS}}])$, $\tilde{\mathbf{h}}_j = \operatorname{LayerNorm}(\mathbf{g}_j \odot \mathbf{c}_j + (1 - \mathbf{g}_j) \odot \mathbf{h}_{\text{CLS}})$.
  3. **3 đầu phân loại đa nhiệm đồng thời:**
     - *Nhánh 1 (Aspect Polarity):* $N$ đầu `Linear(768, 4)` dự đoán `{None, Neg, Neu, Pos}`.
     - *Nhánh 2 (Aspect Detection):* $N$ đầu `Linear(768, 1)` dự đoán nhị phân khía cạnh có xuất hiện hay không.
     - *Nhánh 3 (Auxiliary Global Sentiment):* đầu `Linear(768, 3)` trên `<s>` dự đoán cảm xúc toàn câu (dùng khi train trên UIT-VSFC, bỏ qua với mẫu ghép hoặc ViSFD qua `ignore_index=-100`).
  4. **Compositional Multi-Aspect Mixing (chỉ trên tập Train UIT-VSFC):** Để huấn luyện khả năng nhận diện đa khía cạnh khi VSFC gốc chỉ có 1 chủ đề/câu, nhóm ghép thêm 35% mẫu (3.999 câu) bằng cách nối 2 câu Train khác chủ đề qua từ nối đối lập (*nhưng, tuy nhiên, còn*) hoặc bổ sung (*ngoài ra*), giữ nguyên tập Val và Test gốc để so sánh công bằng. Khi suy luận đa khía cạnh (`decode_multi`), kết hợp xác suất $0{,}5(1 - p_{j,\text{None}}) + 0{,}5\,p_{j,\text{det}} \ge 0{,}5$.

### 4.5. Hàm mất mát
Các mô hình phân loại 3 lớp dùng Cross-Entropy có trọng số $w_c = D / (K \cdot D_c)$ tính trên Train ($D$ là tổng số mẫu Train, $K = 3$ lớp, $D_c$ là số mẫu lớp $c$, cho $\mathbf{w} = (0{,}715;\ 8{,}316;\ 0{,}675)$):
$$\mathcal{L}_{\text{CE}} = -\frac{1}{B}\sum_{i=1}^B w_{y_i}\log p_{i, y_i}$$

Mô hình **ABSA Đa nhiệm v2** (`JointABSALoss`) kết hợp Focal Cross-Entropy (Lin et al., 2017: $\mathcal{L}_{\text{Focal-CE}} = -(1 - p_t)^\gamma \tilde{w}_y \log p_t$ với $\gamma = 1{,}5$, trọng số nhánh $\tilde{w}_{j,s} = \min(w_{j,s}, 10{,}0)$), BCE Detection (`pos_weight` chặn trên $5{,}0$) và Global Sentiment CE:
$$\mathcal{L}_{\text{ABSA-v2}} = \frac{1}{N}\sum_{j=1}^N \mathcal{L}_{\text{Focal-CE}}^{(j)} + \lambda_{\text{det}}\,\mathcal{L}_{\text{BCE}}^{\text{det}} + \lambda_{\text{sent}}\,\mathcal{L}_{\text{CE}}^{\text{sent}}$$
với $\lambda_{\text{det}} = 0{,}5$, và $\lambda_{\text{sent}} = 0{,}3$ (UIT-VSFC) hoặc $0{,}0$ (UIT-ViSFD).

### 4.6. Phân tách phần tự cài đặt và thư viện/mô hình có sẵn

| Loại | Thành phần cụ thể |
|---|---|
| **Nhóm tự cài đặt** | `VietnameseTextCleaner` (`cleaner.py`), script lọc từ điển 1-to-1 miền đại học (`data/build_teencode_dict.py`), script chuẩn hóa dữ liệu VSFC & ViSFD (`prepare_dataset.py`, `prepare_absa_dataset.py`); từ điển + nạp/ghép âm tiết PhoW2V + `BiLSTM` masking & 4 cơ chế gộp (`bilstm.py`); `PhoBERTClassifier`, `PhoBERTABSA`, `PhoBERTABSAMultiTask`, `AspectAttention`, `JointABSALoss`, `build_multi_aspect_mix`, `decode_multi` (`phobert.py`, `absa_model.py`, `sentiment_utils.py`); công cụ phân tích lỗi (`error_analysis.py`), stress-test teencode & mỉa mai (`stress_test.py`), CLI `train.py`/`evaluate.py`, demo `app.py`. |
| **Thư viện & Pretrained** | `scikit-learn` (TF-IDF, LogisticRegression), `PyVi` (`ViTokenizer`), bộ từ điển gốc **ViLexNorm** (EACL 2024), vector tiền huấn luyện **PhoW2V**, encoder **`vinai/phobert-base-v2`** qua HuggingFace `transformers`, `PyTorch`, `Gradio`, `Weights & Biases`. |

---

## 5. Thiết lập thí nghiệm

- **Độ đo:** Accuracy, Macro-Precision, Macro-Recall, **Macro-F1** (trọng tâm), F1-Neu; với ABSA đo **Pair-F1** (đúng cả khía cạnh VÀ cảm xúc), **Detect-F1** (đúng sự xuất hiện của khía cạnh), **Mean Macro-F1** (trung bình theo khía cạnh trên 4 trạng thái) và **Exact Match**.
- **Chọn mô hình & Seed:** Dừng sớm và lưu checkpoint tốt nhất theo `val_macro_f1` (phân loại 3 lớp) hoặc `val_pair_f1` (ABSA). BiLSTM và PhoBERT chính chạy 3 seed (`42, 43, 44`); TF-IDF, PhoBERT ablation và ABSA chạy seed `42`.
- **Phần cứng & Thời gian huấn luyện:**
  - *TF-IDF + LR:* CPU, `< 2 giây`/lượt.
  - *BiLSTM:* CPU, `40–90 giây/epoch` (~10–15 phút/lượt đến khi dừng sớm).
  - *PhoBERT & ABSA v1:* GPU RTX 3050 Laptop 4GB (`fp16`, ~72–77 giây/epoch, ~6 phút/5 epochs) và Google Colab T4 (~2–4 phút/lượt).
  - *ABSA Đa nhiệm v2:* GPU RTX 3050 Laptop 4GB (`batch_size=16`, `fp16`): UIT-VSFC (15.425 mẫu có mix) ~178 giây/epoch (dừng sớm ở epoch 4, tốt nhất epoch 2); UIT-ViSFD (7.786 mẫu) ~98 giây/epoch (~8,3 phút cho 5 epochs).

**Bảng 4.** Siêu tham số huấn luyện.

| Tham số | BiLSTM | PhoBERT / ABSA v1 | ABSA Đa nhiệm v2 |
|---|---|---|---|
| Tối ưu | Adam, lr `1e-3` | AdamW, lr `2e-5`, wd `0,01`, warmup 10% | AdamW, lr `2e-5`, wd `0,01`, warmup 10% |
| Batch size | 32 | 32 | 16 (RTX 3050 4GB, `fp16`) |
| Epoch tối đa / patience | 15 / 3 | 5 / 2 | 5 / 2 |
| Dropout / Grad clip | 0,3 / 5,0 | 0,1 / 1,0 | 0,1 / 1,0 |
| Độ dài tối đa | 100 token | 128 subword | 128 subword |
| Tham số riêng v2 | – | – | `attn_dim=256`, $\gamma=1{,}5$, $\lambda_{\text{det}}=0{,}5$, `mix_ratio=0,35` (VSFC) |

---

## 6. Kết quả và thí nghiệm Ablation

### 6.1. Kết quả chính (UIT-VSFC Test — 3.166 câu)

**Bảng 5.** Kết quả phân loại cảm xúc 3 lớp (%). Trung bình ± độ lệch chuẩn qua 3 seed với BiLSTM và PhoBERT.

| Mô hình | Acc | Macro-P | Macro-R | **Macro-F1** | F1-Neu |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 86,92 | 71,20 | 74,37 | 72,29 | 36,01 |
| BiLSTM + PhoW2V (attention) | 88,39 ± 0,65 | 73,98 ± 0,74 | 77,00 ± 1,79 | 75,08 ± 0,59 | 42,49 ± 2,46 |
| PhoBERT-base-v2 | **93,89 ± 0,11** | **85,68 ± 0,52** | **82,65 ± 1,96** | **83,94 ± 1,10** | **60,67 ± 3,38** |

PhoBERT vượt BiLSTM 8,86 điểm và TF-IDF 11,65 điểm Macro-F1. F1 hai lớp Tiêu cực/Tích cực của cả ba mô hình đều trên 89% (PhoBERT đạt 95,6%), nên khoảng cách chủ yếu đến từ lớp Trung tính (TF-IDF 36%, BiLSTM 42%, PhoBERT 61%). Độ lệch chuẩn của PhoBERT (1,10) cũng bắt nguồn từ F1-Neu dao động từ 57,9 đến 64,4 qua 3 seed (83,00; 83,68; 85,16). Đối chiếu với mốc gốc của bài báo UIT-VSFC (Nguyen et al., 2018 — Maximum Entropy đạt 87,94% F1 tổng thể cảm xúc và 84,03% F1 chủ đề), PhoBERT-base-v2 nâng Accuracy cảm xúc lên 93,89% và nhánh ABSA v2 đạt Accuracy chủ đề 88,25%.

### 6.2. Ablation 1: tách từ hay âm tiết

**Bảng 6.** Ablation 1 trên tập kiểm thử UIT-VSFC (%). Với PhoBERT dùng `clean_word_nopunct` làm mốc mức từ.

| Mô hình | Từ: Acc | Từ: Macro-F1 | Âm tiết: Acc | Âm tiết: Macro-F1 | ΔF1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 86,92 | 72,29 | 86,42 | 71,85 | −0,44 |
| BiLSTM + PhoW2V | 88,39 ± 0,65 | 75,08 ± 0,59 | 88,27 ± 0,45 | 75,23 ± 0,63 | +0,15 |
| PhoBERT | 93,75 | 82,66 | 92,80 | 82,10 | −0,55 |

Chênh lệch dưới 0,6 điểm ở cả ba mô hình do câu ngắn, từ vựng hẹp: bigram âm tiết của TF-IDF, mạng hồi quy của BiLSTM và bộ tách subword BPE của PhoBERT đều nắm bắt được cụm từ cố định.

### 6.3. Ablation 2: có dấu hay không dấu

**Bảng 7.** Ablation 2 trên tập kiểm thử UIT-VSFC (%).

| Mô hình | Có dấu: Macro-F1 | Không dấu: Acc | Không dấu: Macro-F1 | ΔF1 | F1-Neu (có → không) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 72,29 | 86,51 | 71,84 | −0,45 | 36,0 → 35,4 |
| BiLSTM + PhoW2V | 75,08 ± 0,59 | 87,39 ± 0,86 | 73,72 ± 0,88 | −1,36 | 42,5 → 40,3 |
| PhoBERT | 82,66 | 90,11 | 77,21 | **−5,44** | 57,0 → 46,9 |

Mô hình càng phụ thuộc tri thức tiền huấn luyện có dấu càng suy giảm mạnh: PhoBERT giảm 5,44 điểm (F1-Neu tụt 10,1 điểm) vì chữ không dấu bị tách thành subword hiếm và nhập nhằng (*thay* = *thầy / thay / thấy*); BiLSTM mất ánh xạ đúng với PhoW2V (số token khớp trực tiếp giảm từ 3.172 xuống 989).

### 6.4. Các biến thể BiLSTM

**Bảng 8.** Các biến thể BiLSTM mức từ trên tập kiểm thử (%). † = một seed.

| Biến thể | Acc | Macro-F1 | F1-Neu |
|---|---:|---:|---:|
| PhoW2V + attention | 88,39 ± 0,65 | 75,08 ± 0,59 | 42,49 ± 2,46 |
| PhoW2V + mean pooling† | 88,53 | 74,36 | 39,90 |
| PhoW2V + max pooling† | 88,53 | 74,59 | 40,75 |
| PhoW2V + trạng thái ẩn cuối† | 88,12 | 73,97 | 39,89 |
| PhoW2V đóng băng + attention | 87,34 ± 0,39 | 75,39 ± 0,33 | 45,51 ± 0,11 |
| Embedding ngẫu nhiên + attention | 89,56 ± 0,48 | 75,93 ± 0,64 | 43,53 ± 1,37 |

Bốn cơ chế gộp chỉ lệch 1,1 điểm; PhoW2V không vượt trội embedding ngẫu nhiên do khác miền (báo chí vs. phản hồi sinh viên) và chưa chuẩn hóa vị trí dấu thanh. Việc đóng băng PhoW2V giữ cố định 1,12 triệu tham số embedding (hơn nửa tổng tham số) đóng vai trò điều chuẩn, giúp giảm mạnh phương sai qua 3 seed (Macro-F1 75,39 ± 0,33 so với 75,08 ± 0,59; đặc biệt F1-Neu đạt 45,51 ± 0,11 so với 42,49 ± 2,46). Phân tích trọng số attention cho thấy BiLSTM chú ý tốt từ phủ định (*không*: 0,17) nhưng dễ bị kéo lệch bởi từ tích cực cục bộ (*tiếp_thu*: 0,32).

### 6.5. Kết quả mở rộng ABSA Đa nhiệm

#### 6.5.1. Đối sánh ABSA v1 (`<s>`) vs. ABSA Đa nhiệm v2 (`AspectAttention`) trên UIT-VSFC

**Bảng 9.** Kết quả ABSA trên tập kiểm thử gốc UIT-VSFC (3.166 câu, %).

| Độ đo | ABSA v1 (`<s>`) | **ABSA Đa nhiệm v2** | Chênh lệch |
|---|---:|---:|---:|
| Pair-F1 (chủ đề & cảm xúc cùng đúng) | 83,13 | **83,16** | +0,03 |
| Accuracy chủ đề (`Detect-F1`) | 87,87 | **88,25** | +0,38 |
| Macro-F1 chủ đề | **79,08** | 78,89 | −0,19 |
| Macro-F1 cảm xúc (từ nhánh ABSA) | 81,22 | **83,11** | **+1,89** |
| **Mean Macro-F1** (TB 4 chủ đề × 4 trạng thái) | 62,78 | **68,78** | **+6,00** |
| — Chủ đề `lecturer` | 74,09 | **75,73** | +1,64 |
| — Chủ đề `program` | 62,87 | **66,62** | +3,75 |
| — Chủ đề `facility` *(lớp hiếm 4,3%)* | 57,19 | **75,38** | **+18,19** |
| — Chủ đề `others` | 56,99 | **57,38** | +0,39 |
| Nhánh phụ trợ Global Sentiment (Acc / Macro-F1) | – | **93,49 / 82,75** | Tác vụ song song |

Việc bổ sung `AspectAttention`, Focal Loss và Compositional Mixing giúp **Mean Macro-F1 tăng vọt +6,00 điểm** (nhất là chủ đề hiếm *facility* tăng **+18,19 điểm** từ 57,19% lên 75,38%) và đưa cảm xúc lên **83,11%**, tương đương PhoBERT đơn nhiệm cùng seed 42 (83,00%; chênh lệch +0,11 nằm trong độ lệch chuẩn ±1,10), xóa bỏ mức sụt giảm 1,78 điểm của v1 trong khi mở rộng dự đoán chủ đề. Do bốn cải tiến được tích hợp đồng thời, báo cáo chưa tách định lượng đóng góp riêng từng thành phần; tuy nhiên vai trò của `AspectAttention` thể hiện rõ qua khả năng tách hai vế trái chiều và trích từ khóa riêng cho từng khía cạnh. Trên **500 câu kiểm thử ghép đa khía cạnh** tạo từ tập Test UIT-VSFC, ABSA v2 đạt **Pair-F1 = 74,89%** (`P = 71,03%`, `R = 79,20%`), **Detect-F1 = 84,92%** và **Exact Match = 42,80%**.

#### 6.5.2. Kết quả đa khía cạnh thực tế trên UIT-ViSFD (10 khía cạnh)

**Bảng 10.** Kết quả `PhoBERTABSAMultiTask` trên tập Test UIT-ViSFD (2.224 câu, 10 khía cạnh, %).

| Độ đo tổng hợp | Val | Test |
|---|---:|---:|
| **Pair-F1** (đúng cả khía cạnh & cảm xúc) | 79,42 | **79,43** |
| Pair-Precision / Pair-Recall | 76,01 / 83,14 | 75,83 / 83,40 |
| **Detect-F1** (nhận diện khía cạnh xuất hiện) | 90,51 | **89,89** |
| **Mean Macro-F1** (TB 10 khía cạnh × 4 trạng thái) | 70,38 | **72,58** |
| Exact Match (đúng tuyệt đối cả 10 khía cạnh trong câu) | – | 40,42 |

**Bảng 11.** Macro-F1 (4 trạng thái) theo từng khía cạnh trên tập Test UIT-ViSFD (%).

| Khía cạnh | Macro-F1 | Khía cạnh | Macro-F1 |
|---|---:|---|---:|
| `CAMERA` | **83,92** | `DESIGN` | 74,20 |
| `PRICE` | **82,05** | `FEATURES` | 72,45 |
| `BATTERY` | **78,71** | `GENERAL` | 71,14 |
| `PERFORMANCE` | **76,69** | `SCREEN` | 69,70 |
| `SER&ACC` | 65,59 | `STORAGE` *(chỉ 1,2% mẫu)* | 51,37 |

Mô hình nhận diện khía cạnh xuất hiện rất tốt (**Detect-F1 89,89%**) và đạt F1 cao ở các khía cạnh có từ khóa rõ ràng (`CAMERA 83,92%`, `PRICE 82,05%`, `BATTERY 78,71%`). Để đối chiếu tham khảo trên cùng bộ dữ liệu, kiến trúc Bi-LSTM + fastText trong bài báo gốc SA2SL (Luc Phan et al., 2021) đạt F1 nhận diện khía cạnh 84,48% và F1 cảm xúc 63,06% (lưu ý khác biệt về mô hình và quy trình đánh giá). Trên bộ đánh giá có trung bình 3,02 khía cạnh mỗi câu (85,3% câu chứa ≥ 2 khía cạnh), tỷ lệ khớp tuyệt đối toàn bộ vector 10 khía cạnh (**Exact Match**) đạt 40,42%. Khía cạnh `STORAGE` thấp nhất (`51,37%`) do dữ liệu quá thưa (chỉ 1,2% mẫu).

---

## 7. Phân tích lỗi và trực quan hóa

Phân tích lỗi 3 mô hình chính trên 3.166 câu Test UIT-VSFC thực hiện bằng `src/utils/error_analysis.py` và `notebooks/02_error_analysis.ipynb`.

![Confusion matrix chuẩn hóa theo hàng của ba mô hình](figures/confusion_matrices.png)

**Hình 1.** Confusion matrix chuẩn hóa theo hàng của ba mô hình chính trên UIT-VSFC (hàng: nhãn thật; cột: nhãn dự đoán).

**Lớp Trung tính là điểm nghẽn chính.** PhoBERT chỉ đoán đúng 51,5% câu Trung tính (29,9% nhầm sang Tích cực, 18,6% sang Tiêu cực). Có 119 câu cả ba mô hình cùng sai, trong đó 51 câu là Trung tính (gần 1/3 lớp Trung tính tập Test), thường là câu mô tả chứa từ khen (*"dạy kỹ các phần quan trọng ."*, *"làm được nhiều bài tập ."*).

**Bảng 12.** Tỉ lệ lỗi (%) theo nhóm câu trên tập kiểm thử UIT-VSFC.

| Nhóm câu | Số câu | TF-IDF | BiLSTM | PhoBERT |
|---|---:|---:|---:|---:|
| Toàn bộ | 3.166 | 13,1 | 11,2 | 6,2 |
| Câu hai vế (*nhưng, tuy, mặc dù…*) | 142 | 23,9 | 26,1 | 13,4 |
| Câu còn lại | 3.024 | 12,6 | 10,5 | 5,9 |
| Câu ngắn (≤ 5 từ) | 310 | 19,4 | 14,5 | 9,0 |
| Chủ đề *lecturer* | 2.290 | 11,1 | 8,5 | 4,7 |
| Chủ đề *program* | 572 | 17,0 | 16,4 | 10,0 |
| Chủ đề *others* | 159 | 35,2 | 36,5 | 18,9 |
| Chủ đề *facility* | 145 | 4,1 | 4,8 | 2,1 |

- **Câu hai vế khen–chê** có tỉ lệ lỗi gấp 1,9–2,5 lần câu thường; nhiều ca nhãn gốc không nhất quán theo vế trước hay vế sau.
- **Lợi thế ngữ cảnh của PhoBERT:** Có 111 câu PhoBERT đúng mà cả TF-IDF và BiLSTM đều sai (vd. *"thi cuối kỳ đến và chúng em chưa học được hết môn mạng , không có buổi ôn tập , không có đề cương ."*, *"không có , giáo viên dạy rất ổn !"*); ngược lại chỉ 50 câu TF-IDF đúng mà PhoBERT sai.
- **Nhiễu nhãn gốc:** Một số lỗi tự tin $\ge 0{,}98$ của PhoBERT do nhãn gốc gán nhầm (vd. *"dạy dễ hiểu , không bị rối ."* gán Tiêu cực; *"cách dạy của thầy rất có vấn đề ."* gán Tích cực).
- **Stress-test độ bền với Teencode nặng (`stress_test.py`, `profile=harsh`, `seed=42`):** Do UIT-VSFC Test gốc chỉ có 4 câu mỉa mai, 3 câu teencode và 2 câu không dấu tự nhiên, nhóm tổng hợp thêm bộ kiểm thử teencode mức nặng (`13.670` lượt biến đổi trên `34,3%` token — gồm viết tắt, `124` lượt kéo dài ký tự và `4.742` lượt rớt dấu), tác động tới **3.093 / 3.166 câu Test** (97,7%; **2.553** câu đổi trúng từ mang cảm xúc). Mốc *Gốc chuẩn* đo trên **checkpoint seed 42 đã qua bộ lọc ViLexNorm 1.602 mục** (nên khác nhẹ so với trung bình 3 seed ở Bảng 5). Kết quả đo Macro-F1 (%) trong Bảng 13 cho thấy:
  - **PhoBERT bền vững nhất** (chỉ tụt **−8,90** điểm toàn bộ và **−10,93** điểm khi đổi trúng từ cảm xúc) nhờ cơ chế tách subword BPE và tri thức web OSCAR trong tập tiền huấn luyện 140GB.
  - **BiLSTM tụt sâu nhất** (**−19,02** điểm toàn bộ; **−21,37** điểm ở từ cảm xúc) do từ lạ rơi khỏi từ điển đóng kín bị sụp về token `<unk>`, làm nhiễu cả chuỗi trạng thái ẩn lẫn Attention.
  - **Bộ từ điển ViLexNorm (1.602 mục, 0 lỗi đổi nhầm)** giúp cứu lại **+7,15** điểm (LR), **+7,46** điểm (BiLSTM) và **+4,17** điểm ở nhóm từ cảm xúc (PhoBERT) mà không cần huấn luyện lại. Phần sụt giảm còn dư (**−6,68** đến **−11,55**) đến từ hiện tượng kéo dài chữ và rớt dấu vốn chưa phủ hết bằng từ điển tĩnh.

**Bảng 13.** Stress-test Teencode nặng (`harsh`) trên toàn bộ 3.166 câu Test UIT-VSFC (Macro-F1 %, seed 42, mốc Gốc đã qua ViLexNorm 1.602 mục).

| Mô hình | Gốc chuẩn | Tắt chuẩn hóa (`Δ` tụt) | Bật ViLexNorm (`Δ` cứu lại) | Tụt dư (`residual`) | Tụt ở nhóm từ cảm xúc (`n=2.553`) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 72,34 | 54,76 (−17,57) | 61,91 (+7,15) | −10,42 | −18,52 (cứu +7,32) |
| BiLSTM + PhoW2V | 74,45 | 55,43 (−19,02) | 62,90 (+7,46) | −11,55 | −21,37 (cứu +8,18) |
| **PhoBERT-base-v2** | **83,00** | **74,10 (−8,90)** | **76,32 (+2,22)** | **−6,68** | **−10,93 (cứu +4,17)** |

- **Stress-test Mỉa mai (`data/sarcasm_stress_test.csv` — 20 câu: 16 câu mỉa mai + 4 câu đối chứng):** Độ chính xác (mỉa mai / đối chứng / tổng) lần lượt là `TF-IDF + LR`: **75,00% / 50,00% / 70,00%** (12/16, 2/4), `BiLSTM`: **62,50% / 25,00% / 55,00%** (10/16, 1/4), và `PhoBERT`: **56,25% / 75,00% / 60,00%** (9/16, 3/4). Việc TF-IDF và BiLSTM cao trên 16 câu mỉa mai nhưng tụt xuống 50% và 25% ở 4 câu đối chứng cho thấy chúng không thực sự hiểu mỉa mai mà có thiên kiến đoán nghiêng về Tiêu cực (trùng nhãn 16 câu mỉa mai); ngược lại PhoBERT đúng cao nhất ở nhóm đối chứng (75,00%) nhưng hay bị từ khen bề mặt (*"Hay thật đấy..."*) đánh lừa trên câu mỉa mai do thiếu mẫu huấn luyện.

**Phân tích định tính và trực quan hóa Attention trên ABSA Đa nhiệm v2:**
- Trên **UIT-ViSFD Test**, mô hình dự đoán chuẩn xác nhiều câu dài 4–6 khía cạnh cùng lúc, ví dụ: *"Sản phẩm tốt, pin sài cả ngày chưa hết, chơi game lướt web rất mượt, chụp hình đẹp, cầm vừa tay..."* → `CAMERA:Pos | BATTERY:Pos | PERFORMANCE:Pos | DESIGN:Pos | PRICE:Pos | GENERAL:Pos`, hay câu khen chê hỗn hợp *"Mua đc 1 tuần và đt sài khá tốt.. Giá tầm trung mà v là ok lắm rồi. Pin cực kì mạnh. Điểm yếu là cam..."* → `CAMERA:Neu | BATTERY:Pos | PRICE:Neu | GENERAL:Pos`.
- Kiểm tra trọng số `AspectAttention` trên câu tự nhập *"Pin trâu, chụp ảnh đẹp, màn hình sắc nét nhưng giá hơi cao và máy chơi game hơi nóng."* cho thấy mô hình tách đồng thời **5 khía cạnh** và mỗi query chú ý đúng cụm từ tương ứng: `SCREEN → Positive (0,792)` chú ý vào *màn hình, sắc, nét*; `CAMERA → Positive (0,608)` chú ý vào *ảnh, chụp, đẹp*; `BATTERY → Positive (0,491)` chú ý vào *trâu, Pin*; `PERFORMANCE → Neutral (0,584)` chú ý vào *nóng, chơi, game*; `PRICE → Negative (0,881)` chú ý vào *giá, cao, nhưng*.

---

## 8. Demo ứng dụng

Demo web xây dựng bằng Gradio (`app.py`) gồm hai tab:
1. **So sánh 3 mô hình (Cảm xúc 3 lớp):** Chạy song song TF-IDF + LR, BiLSTM + PhoW2V và PhoBERT-base-v2 trên cùng một câu nhập vào (tiền xử lý chuẩn riêng cho từng mô hình: `clean_word_nopunct` và `clean_word_keep_punct`, tích hợp sẵn chuẩn hóa ViLexNorm 1.602 mục teencode & 59 mục emoji), kèm bảng tổng hợp xác suất.
2. **Theo chủ đề / khía cạnh (ABSA):** Trả về đồng thời nhiều cặp `(Chủ đề/Khía cạnh, Cảm xúc, Độ tin cậy)` kèm cột **Từ khóa nổi bật (Attention)** và nhãn **Cảm xúc tổng thể (nhánh phụ trợ)** (khi chạy ở chế độ `vsfc_topic`). Hỗ trợ chuyển đổi giữa UIT-VSFC (`absa_multitask.pt`) và UIT-ViSFD (`--absa-ckpt models/checkpoints/absa_visfd.pt`).

Toàn bộ trọng số các mô hình (`baseline_tfidf_word.pkl`, `bilstm.pt`, `bilstm.vocab.json`, `phobert.pt`, `absa.pt`, `absa_multitask.pt`, `absa_visfd.pt`) được lưu tại **[Google Drive Checkpoints](https://drive.google.com/drive/folders/1A2HNSZ_C8g4Vp78ZtkMMfz0Gywf_ZTEL?usp=sharing)** để tải về `models/checkpoints/` và chạy demo ngay mà không cần huấn luyện lại.

```bash
pip install -r requirements.txt
python app.py                                              # VSFC 3 mô hình + ABSA v2
python app.py --absa-ckpt models/checkpoints/absa_visfd.pt # dùng thêm UIT-ViSFD 10 khía cạnh
python app.py --share                                      # tạo link công khai *.gradio.live
```

---

## 9. Kết luận và hướng phát triển

Trên UIT-VSFC, PhoBERT-base-v2 vượt rõ hai mô hình cơ sở (Macro-F1 83,94% so với 75,08% và 72,29%) nhờ hiểu ngữ cảnh câu hai vế và lớp Trung tính tốt hơn. Tách từ gần như không ảnh hưởng trên cả ba mô hình ($|\Delta F_1| < 0{,}6$ điểm), trong khi văn bản không dấu làm PhoBERT suy giảm mạnh nhất ($-5{,}44$ điểm). Với bài toán mở rộng ABSA, kiến trúc **PhoBERT Đa nhiệm v2** (`AspectAttention` + Gated Fusion + Focal Loss) mang lại bước nhảy rõ rệt: tăng **+6,00 điểm Mean Macro-F1** trên UIT-VSFC và đạt **Pair-F1 79,43% / Detect-F1 89,89%** trên bộ đa khía cạnh thật **UIT-ViSFD (10 khía cạnh)**, đồng thời giải thích được từ khóa chú ý của từng khía cạnh trên giao diện demo.

**Hướng phát triển:** Thay PyVi bằng RDRSegmenter (VnCoreNLP) đúng chuẩn PhoBERT; bổ sung bước **nén ký tự lặp** (*hayyyy → hay*) và **chuẩn hóa theo ngữ cảnh kiểu ViSoLex (COLING 2025)** cho teencode kéo dài/rớt dấu; xử lý lớp Trung tính và khía cạnh cực hiếm (`STORAGE`) bằng tăng cường dữ liệu có kiểm soát; rà soát nhiễu nhãn gốc; huấn luyện trộn văn bản có dấu và không dấu.

---

## Hạn chế (Limitations)

- **Về dữ liệu:** Tập Val UIT-VSFC chỉ có 73 câu Trung tính làm tiêu chí dừng sớm dao động mạnh; tồn tại nhiễu nhãn gốc ở VSFC; trên UIT-ViSFD, khía cạnh `STORAGE` chỉ chiếm 1,2% mẫu khiến Macro-F1 lớp này thấp (`51,37%`); bộ dữ liệu không có đủ câu mỉa mai tự nhiên (stress-test mỉa mai mới 20 câu).
- **Về phương pháp:** Dùng PyVi thay RDRSegmenter cho PhoBERT và chưa chuẩn hóa vị trí dấu thanh cho PhoW2V; từ điển tĩnh ViLexNorm 1.602 mục chưa xử lý được từ kéo dài chữ hoặc mất dấu; chưa tìm kiếm siêu tham số diện rộng.
- **Về đánh giá:** Các lượt Ablation PhoBERT, stress-test và ABSA v2 (UIT-VSFC & UIT-ViSFD) mới chạy 1 seed (seed 42); chưa tách ablation nội bộ cho từng thành phần của ABSA v2 và chưa chạy ABSA v1 trên UIT-ViSFD; Ablation 2 và stress-test teencode dùng nhiễu nhân tạo; tỉ lệ ghép câu đa khía cạnh (`mix_ratio=0,35`) trên VSFC là tăng cường tổng hợp chứ không thay thế hoàn toàn nhãn đa khía cạnh gán tay như UIT-ViSFD.

---

## Đóng góp của thành viên

| Thành viên | Công việc phụ trách | Tỉ lệ |
|---|---|---:|
| **Nguyễn Tiến Dũng** *(TV1 — 24022301)* | Pipeline tiền xử lý (`cleaner.py`), lọc từ điển ViLexNorm (1.602 mục) & emoji (`build_teencode_dict.py`), xuất dữ liệu chuẩn, EDA; TF-IDF + LR; Ablation 2 & Stress-test (`stress_test.py`) | 33,3% |
| **Hoàng Quốc Hùng** *(TV2 — 24022343)* | Từ điển và nạp PhoW2V; cài đặt BiLSTM (masking, attention và các cách gộp); Ablation 1 trên cả ba mô hình; CLI `train.py` / `evaluate.py`; xuất Hub | 33,3% |
| **Nguyễn Duy Hưng** *(TV3 — 24022349)* | Tinh chỉnh PhoBERT; thiết kế & huấn luyện ABSA Đa nhiệm (v1 & v2 trên UIT-VSFC + UIT-ViSFD); phân tích lỗi; demo Gradio | 33,3% |

---

## Khai báo sử dụng công cụ AI

Trong quá trình thực hiện bài tập lớn, nhóm có sử dụng các công cụ AI gồm **Gemini**, **Claude** và **ChatGPT** vào việc: (i) gợi ý cấu trúc mã nguồn, refactor chú thích và gỡ lỗi môi trường/PyTorch; (ii) hỗ trợ chuyển đổi và biên tập báo cáo sang định dạng Markdown/LaTeX chuẩn ACL. Toàn bộ thiết kế thí nghiệm, huấn luyện, đối chiếu số liệu từ log, phân tích lỗi thủ công và kiểm thử demo đều do các thành viên trực tiếp thực hiện, rà soát và chịu trách nhiệm hoàn toàn khi vấn đáp.

---

## Tài liệu tham khảo

- Bahdanau, D., Cho, K., and Bengio, Y. 2015. Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR 2015*.
- Caruana, R. 1997. Multitask Learning. *Machine Learning*, 28(1):41–75.
- Graves, A. and Schmidhuber, J. 2005. Framewise Phoneme Classification with Bidirectional LSTM and Other Neural Network Architectures. *Neural Networks*, 18(5–6):602–610.
- Hochreiter, S. and Schmidhuber, J. 1997. Long Short-Term Memory. *Neural Computation*, 9(8):1735–1780.
- Kingma, D. P. and Ba, J. 2015. Adam: A Method for Stochastic Optimization. *ICLR 2015*.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., and Dollár, P. 2017. Focal Loss for Dense Object Detection. *ICCV 2017*, pp. 2980–2988.
- Liu, Y., Ott, M., Goyal, N., et al. 2019. RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv:1907.11692*.
- Loshchilov, I. and Hutter, F. 2019. Decoupled Weight Decay Regularization. *ICLR 2019*.
- Luc Phan, L., Pham, P. H., Nguyen, K. T.-T., et al. 2021. SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence. *KSEM 2021*.
- Nguyen, A. T., Dao, M. H., and Nguyen, D. Q. 2020a. A Pilot Study of Text-to-SQL Semantic Parsing for Vietnamese. *Findings of EMNLP 2020*.
- Nguyen, A. T.-H., Nguyen, D. H., and Nguyen, K. V. 2025. ViSoLex: An Open-Source Repository for Vietnamese Social Media Lexical Normalization. *COLING 2025: System Demonstrations*.
- Nguyen, D. Q. and Nguyen, A. T. 2020. PhoBERT: Pre-trained Language Models for Vietnamese. *Findings of EMNLP 2020*.
- Nguyen, K. V., Nguyen, V. D., Nguyen, P. X. V., Truong, T. T. H., and Nguyen, N. L.-T. 2018. UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis. *KSE 2018*.
- Nguyen, T.-N., Le, T.-P., and Nguyen, K. V. 2024. ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text. *EACL 2024*, pp. 1421–1437.
- Pontiki, M., Galanis, D., Pavlopoulos, J., et al. 2014. SemEval-2014 Task 4: Aspect Based Sentiment Analysis. *SemEval 2014*.

---

## Phụ lục: Hướng dẫn tái lập kết quả

```bash
pip install -r requirements.txt
python data/prepare_dataset.py                                  # data/processed/{train,val,test}.csv (UIT-VSFC)
python data/prepare_absa_dataset.py --from-hf visolex/ViSFD     # data/processed_absa/{train,val,test}.csv (UIT-ViSFD)

python train.py --model lr --text-mode word
python train.py --model bilstm --seeds 42 43 44
python train.py --model bilstm --text-col clean_syllable --tag syllable --seeds 42 43 44
python train.py --model bilstm --text-col clean_no_accent --tag noaccent --seeds 42 43 44
python train.py --model bilstm --freeze-embeddings --tag frozen --seeds 42 43 44
python train.py --model bilstm --no-pretrained --tag random --seeds 42 43 44

python train.py --model phobert --seeds 42 43 44
python -m src.models.absa_model --arch cls
python -m src.models.absa_model --arch multitask --tag multitask --batch-size 16
python -m src.models.absa_model --mode visfd --arch multitask --tag visfd --batch-size 16 --lambda-sent 0.0

python evaluate.py --latex --all
python stress_test.py
python app.py --share
```
