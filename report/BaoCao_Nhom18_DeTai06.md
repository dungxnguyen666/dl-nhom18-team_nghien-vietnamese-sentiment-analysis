# Phân tích cảm xúc phản hồi sinh viên tiếng Việt: so sánh TF-IDF, BiLSTM và PhoBERT trên UIT-VSFC

**Bài tập lớn Học sâu – Nhóm 18 – Đề tài 06**

| Thành viên | Họ và tên | MSSV |
|---|---|---|
| Thành viên 1 | Nguyễn Tiến Dũng | 24022301 |
| Thành viên 2 | Hoàng Quốc Hùng | 24022343 |
| Thành viên 3 | Nguyễn Duy Hưng | 24022349 |

- Mã nguồn: https://github.com/dungxnguyen666/dl-nhom18-team_nghien-vietnamese-sentiment-analysis
- Mô hình đã tinh chỉnh: https://huggingface.co/HQH56/phobert-base-v2-vsfc
- Demo: giao diện web Gradio, link công khai được cung cấp khi trình bày (xem Mục 8).

---

## Tóm tắt

Chúng tôi xây dựng và so sánh ba mô hình phân loại cảm xúc ba lớp (Tiêu cực, Trung tính, Tích cực) trên bộ phản hồi sinh viên UIT-VSFC: TF-IDF kết hợp hồi quy logistic, BiLSTM với embedding PhoW2V và attention pooling, và PhoBERT-base-v2 được tinh chỉnh. Ba mô hình dùng chung một bộ dữ liệu đã tiền xử lý, cùng cách xử lý mất cân bằng lớp và cùng độ đo. PhoBERT đạt Macro-F1 **83,94 ± 1,10** trên tập kiểm thử, cao hơn BiLSTM (75,08 ± 0,59) và TF-IDF (72,29). Phần lớn khoảng cách giữa các mô hình đến từ lớp Trung tính, lớp chỉ chiếm 4% dữ liệu huấn luyện. Hai thí nghiệm ablation cho thấy tách từ gần như không ảnh hưởng (|ΔF1| < 0,6 điểm), trong khi bỏ dấu làm PhoBERT giảm 5,44 điểm Macro-F1, nhiều hơn hẳn BiLSTM (1,36) và TF-IDF (0,45). Chúng tôi mở rộng bài toán sang phân tích cảm xúc theo chủ đề bằng học đa nhiệm trên PhoBERT (pair-F1 83,13), phân tích lỗi của cả ba mô hình và xây dựng demo web bằng Gradio.

## 1. Giới thiệu

Phản hồi của sinh viên về giảng viên, chương trình và cơ sở vật chất là nguồn thông tin quan trọng để cải thiện chất lượng đào tạo, nhưng số lượng lớn khiến việc đọc thủ công tốn kém. Phân tích cảm xúc tự động giúp tổng hợp nhanh mức độ hài lòng và phát hiện các vấn đề tiêu cực. Với tiếng Việt, bài toán có thêm ba khó khăn: từ ghép gồm nhiều âm tiết nên cần tách từ; văn bản trên mạng thường viết không dấu hoặc dùng teencode; và trong dữ liệu thực tế, câu trung tính rất hiếm nên mô hình dễ bỏ qua lớp này.

Đóng góp của báo cáo:

1. Cài đặt ba mô hình đại diện cho ba thế hệ phương pháp (đặc trưng thưa, mạng hồi quy với embedding tĩnh, mô hình ngôn ngữ tiền huấn luyện) trên **cùng một pipeline** dữ liệu, cùng trọng số lớp và cùng tiêu chí chọn mô hình, để phép so sánh công bằng.
2. Hai thí nghiệm ablation trên **cả ba** mô hình: (i) tách từ so với âm tiết, (ii) có dấu so với không dấu.
3. Mở rộng sang phân tích cảm xúc theo chủ đề (ABSA) bằng một encoder PhoBERT dùng chung và nhiều đầu phân loại.
4. Phân tích lỗi định lượng và định tính, cùng một demo web cho phép thử trực tiếp.

## 2. Các nghiên cứu liên quan

**Dữ liệu.** UIT-VSFC (Nguyen et al., 2018) gồm hơn 16 nghìn câu phản hồi sinh viên, mỗi câu được gán một nhãn cảm xúc và một nhãn chủ đề. Đây là bộ dữ liệu chuẩn cho phân tích cảm xúc tiếng Việt trong lĩnh vực giáo dục. UIT-ViSFD (Luc Phan et al., 2021) là bộ đánh giá điện thoại có nhãn khía cạnh, dùng cho ABSA tiếng Việt.

**Biểu diễn từ và mạng hồi quy.** LSTM (Hochreiter and Schmidhuber, 1997) và BiLSTM (Graves and Schmidhuber, 2005) là kiến trúc phổ biến cho phân loại văn bản trước thời kỳ Transformer, thường được kết hợp với attention (Bahdanau et al., 2015) để gộp chuỗi trạng thái ẩn thành vector câu. Với tiếng Việt, PhoW2V (Nguyen et al., 2020a) cung cấp vector Word2Vec 300 chiều ở cả mức từ và mức âm tiết, huấn luyện trên 20GB văn bản.

**Mô hình ngôn ngữ tiền huấn luyện.** PhoBERT (Nguyen and Nguyen, 2020) là mô hình đơn ngữ quy mô lớn đầu tiên cho tiếng Việt, theo kiến trúc RoBERTa (Liu et al., 2019) và được tiền huấn luyện trên văn bản đã tách từ. Phiên bản `phobert-base-v2` được huấn luyện trên khoảng 140GB văn bản.

**ABSA và học đa nhiệm.** ABSA được chuẩn hóa từ SemEval-2014 (Pontiki et al., 2014). Học đa nhiệm (Caruana, 1997) chia sẻ biểu diễn giữa các tác vụ liên quan; ở đây mỗi khía cạnh là một tác vụ phân loại dùng chung encoder.

## 3. Dữ liệu

### 3.1. UIT-VSFC

Chúng tôi dùng bản UIT-VSFC trên HuggingFace (`tridm/UIT-VSFC`) với cách chia train/val/test gốc. Bảng 1 cho thấy dữ liệu mất cân bằng nặng: lớp Trung tính chỉ chiếm 4,0% tập huấn luyện.

**Bảng 1.** Phân bố nhãn cảm xúc.

| Tập | Số câu | Tiêu cực | Trung tính | Tích cực |
|---|---:|---:|---:|---:|
| Train | 11.426 | 5.325 (46,6%) | 458 (4,0%) | 5.643 (49,4%) |
| Val | 1.583 | 705 (44,5%) | 73 (4,6%) | 805 (50,9%) |
| Test | 3.166 | 1.409 (44,5%) | 167 (5,3%) | 1.590 (50,2%) |

Mỗi câu thuộc một trong bốn chủ đề. Trên tập huấn luyện: giảng viên (*lecturer*) 71,5%, chương trình (*program*) 19,3%, khác (*others*) 4,9%, cơ sở vật chất (*facility*) 4,3%. Phân bố cảm xúc khác nhau rõ rệt giữa các chủ đề: 95,4% câu về cơ sở vật chất là Tiêu cực, trong khi câu Trung tính tập trung ở chủ đề *others* (28,6% so với 2,3% ở *lecturer*).

Một số đặc điểm của dữ liệu gốc ảnh hưởng tới thiết kế tiền xử lý:
- Toàn bộ câu đã được viết thường và dấu câu đã được tách bằng khoảng trắng.
- Biểu tượng cảm xúc đã được mã hóa thành từ, ví dụ `colonsmile`, `colonsad`, `doubledot` (khoảng 0,8% số câu).
- Câu ngắn: sau tách từ trung bình 9,6 từ (P95 = 24, P99 = 39); ở mức âm tiết trung bình 12,7 âm tiết (P99 = 48). Độ dài tối đa 100 token cho BiLSTM và 128 subword cho PhoBERT đủ bao phủ gần như toàn bộ câu.

### 3.2. Tiền xử lý

Toàn bộ tiền xử lý nằm trong `src/preprocessing/cleaner.py` và chỉ chạy một lần bằng `data/prepare_dataset.py`. Các bước:

1. Chuẩn hóa Unicode NFC.
2. Xóa URL và thẻ HTML.
3. Thay emoji và mã biểu tượng (20 mục, gồm các mã của VSFC như `colonsmile`) bằng token `tích_cực` hoặc `tiêu_cực`.
4. Chuẩn hóa teencode bằng từ điển 35 mục, ví dụ *ko → không*, *đc → được*, *sv → sinh viên*.
5. Viết thường, xóa ký tự đặc biệt (bản cho PhoBERT giữ lại `. , ! ? ; :`).
6. Tách từ bằng PyVi, ví dụ *giáo trình* → *giáo_trình*.
7. Với cột không dấu: bỏ dấu thanh và đổi *đ → d* **sau** khi tách từ, để ranh giới từ giống hệt cột có dấu.

Kết quả là một file CSV cố định cho mỗi tập, với năm cột văn bản dùng chung cho cả nhóm (Bảng 2). Nhờ vậy, mọi khác biệt giữa các thí nghiệm chỉ đến từ mô hình hoặc từ cột đầu vào được chọn.

**Bảng 2.** Các phiên bản văn bản sau tiền xử lý.

| Cột | Dùng cho | Ví dụ |
|---|---|---|
| `raw_text` | Hiển thị, phân tích lỗi | *thầy nhiệt tình , quan tâm tới sinh viên .* |
| `clean_word_nopunct` | TF-IDF, BiLSTM | *thầy nhiệt_tình quan_tâm tới sinh_viên* |
| `clean_word_keep_punct` | PhoBERT, ABSA | *thầy nhiệt_tình , quan_tâm tới sinh_viên .* |
| `clean_syllable` | Ablation 1 | *thầy nhiệt tình quan tâm tới sinh viên* |
| `clean_no_accent` | Ablation 2 | *thay nhiet_tinh quan_tam toi sinh_vien* |

## 4. Phương pháp

### 4.1. TF-IDF + Logistic Regression

Văn bản được biểu diễn bằng TF-IDF trên unigram và bigram (tối đa 10.000 đặc trưng, tần suất dạng 1 + log tf). Bộ vector hóa chỉ được fit trên tập huấn luyện để tránh rò rỉ thông tin. Bộ phân loại là hồi quy logistic đa lớp (C = 1, `class_weight='balanced'`).

### 4.2. BiLSTM với embedding PhoW2V

**Từ điển và embedding.** Từ điển xây trên tập huấn luyện với hai chỉ số đặc biệt `<pad>` = 0 và `<unk>` = 1; ở mức từ có 3.734 token. Ma trận embedding 300 chiều được khởi tạo từ PhoW2V theo ba trường hợp:
- token có trong PhoW2V thì lấy trực tiếp (3.172 token);
- từ ghép không có trong PhoW2V thì lấy trung bình vector các âm tiết thành phần (237 token);
- còn lại khởi tạo ngẫu nhiên N(0; 0,1²) (325 token).

Độ phủ đạt 91,3% ở mức từ và 86,8% ở mức âm tiết. Embedding tiếp tục được cập nhật khi huấn luyện.

**Kiến trúc.** Embedding đi qua dropout rồi vào BiLSTM hai tầng, 128 chiều ẩn mỗi hướng, cho $\mathbf{h}_t \in \mathbb{R}^{256}$. Mô hình dùng masking ở hai mức:
- Ở mức LSTM, chuỗi được đóng gói theo độ dài thực (`pack_padded_sequence`), nên chiều ngược không bắt đầu từ các token đệm.
- Ở mức gộp, vector câu được tính bằng attention cộng, trong đó vị trí đệm bị loại khỏi softmax:

$$u_t = \mathbf{v}^\top \tanh(\mathbf{W}\mathbf{h}_t + \mathbf{b}),\quad u_t = -\infty \text{ nếu } w_t = \texttt{<pad>},\quad \alpha_t = \operatorname{softmax}_t(u_t),\quad \mathbf{s} = \sum_t \alpha_t \mathbf{h}_t$$

Vector $\mathbf{s}$ qua dropout và một lớp tuyến tính ra ba lớp. Chúng tôi cài thêm ba cách gộp khác để so sánh: trung bình có mask, cực đại có mask, và trạng thái ẩn cuối của hai chiều. Mô hình mức từ có khoảng 2,02 triệu tham số, trong đó 1,12 triệu thuộc lớp embedding.

### 4.3. PhoBERT

Chúng tôi tinh chỉnh `vinai/phobert-base-v2` (khoảng 135 triệu tham số) trên cột `clean_word_keep_punct`, vì PhoBERT được tiền huấn luyện trên văn bản đã tách từ và có dấu câu. Vector của token `<s>` ở tầng cuối đi qua dropout 0,1 và một lớp tuyến tính ra ba lớp. Câu được đệm động theo batch, cắt ở 128 subword.

### 4.4. Mở rộng: phân tích cảm xúc theo chủ đề (ABSA)

UIT-VSFC gán mỗi câu một chủ đề và một cảm xúc, nên chúng tôi xây dựng bài toán dự đoán cặp **(chủ đề, cảm xúc)** dưới dạng học đa nhiệm:

- **Kiến trúc:** một encoder PhoBERT dùng chung và bốn đầu phân loại, mỗi đầu ứng với một chủ đề. Mỗi đầu dự đoán bốn trạng thái: None, Tiêu cực, Trung tính, Tích cực.
- **Nhãn:** chủ đề của câu mang nhãn cảm xúc tương ứng, ba chủ đề còn lại là None.
- **Hàm mất mát:** trung bình cross-entropy của bốn đầu. Mỗi đầu có trọng số lớp riêng, chặn trên ở 10, vì trạng thái None chiếm phần lớn nhãn.
- **Giải mã:** chủ đề là đầu có xác suất "được nhắc tới" $1 - p_{\text{None}}$ cao nhất; cảm xúc là trạng thái có xác suất cao nhất trong ba trạng thái còn lại của đầu đó.

Mã nguồn hỗ trợ thêm chế độ đa khía cạnh cho UIT-ViSFD (một câu có thể nhắc nhiều khía cạnh), nhưng chúng tôi chưa chạy thí nghiệm ở chế độ này.

## 5. Thiết lập thí nghiệm

**Độ đo.** Accuracy, Macro-Precision, Macro-Recall và trọng tâm là **Macro-F1**. Chúng tôi báo cáo thêm F1 của lớp Trung tính (F1-Neu), vì đây là lớp quyết định khoảng cách giữa các mô hình.

**Mất cân bằng lớp.** Cả ba mô hình dùng trọng số lớp $w_c = N / (K \cdot N_c)$ tính trên tập huấn luyện, cho $\mathbf{w} = (0{,}715;\ 8{,}316;\ 0{,}675)$ với (Tiêu cực, Trung tính, Tích cực).

**Chọn mô hình.** Dừng sớm và chọn epoch tốt nhất theo Macro-F1 trên tập kiểm định; mọi số liệu trong báo cáo là trên tập kiểm thử.

**Seed.**
- BiLSTM và PhoBERT (mô hình chính) chạy ba seed (42, 43, 44); báo cáo trung bình ± độ lệch chuẩn.
- TF-IDF + LR gần như tất định nên chạy một lần.
- Các lượt ablation của PhoBERT chạy một seed do giới hạn GPU.

**Phần cứng.** TF-IDF và BiLSTM chạy trên CPU (BiLSTM khoảng 40–90 giây mỗi epoch). PhoBERT và ABSA chạy trên GPU Tesla T4 (Google Colab) với fp16.

**Bảng 3.** Siêu tham số.

| | BiLSTM | PhoBERT / ABSA |
|---|---|---|
| Tối ưu | Adam, lr 1e-3 | AdamW, lr 2e-5, weight decay 0,01, warmup tuyến tính 10% |
| Batch | 32 | 32 |
| Epoch tối đa / patience | 15 / 3 | 5 / 2 |
| Dropout | 0,3 | 0,1 |
| Cắt gradient | 5,0 | 1,0 |
| Độ dài tối đa | 100 token | 128 subword |

## 6. Kết quả

### 6.1. Kết quả chính

**Bảng 4.** Kết quả trên tập kiểm thử UIT-VSFC (%). Trung bình ± độ lệch chuẩn qua 3 seed với BiLSTM và PhoBERT.

| Mô hình | Acc | Macro-P | Macro-R | **Macro-F1** | F1-Neu |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 86,92 | 71,20 | 74,37 | 72,29 | 36,01 |
| BiLSTM + PhoW2V (attention) | 88,39 ± 0,65 | 73,98 ± 0,74 | 77,00 ± 1,79 | 75,08 ± 0,59 | 42,49 ± 2,46 |
| PhoBERT-base-v2 | **93,89 ± 0,11** | **85,68 ± 0,52** | **82,65 ± 1,96** | **83,94 ± 1,10** | **60,67 ± 3,38** |

PhoBERT vượt BiLSTM 8,9 điểm và TF-IDF 11,7 điểm Macro-F1. Phần lớn khoảng cách đến từ lớp Trung tính:
- **Lớp Tiêu cực và Tích cực:** F1 của cả ba mô hình đều trên 89% (PhoBERT 95,6% và 95,6%; BiLSTM 90,8% và 92,0%).
- **Lớp Trung tính:** F1 chỉ đạt 36% với TF-IDF, 42% với BiLSTM và 61% với PhoBERT.

Hai mô hình cơ sở có Macro-Recall cao hơn Macro-Precision: trọng số lớn của lớp Trung tính khiến chúng dự đoán Trung tính nhiều, nhưng độ chính xác của lớp này chỉ khoảng 30–36%. PhoBERT thì ngược lại, chính xác hơn nhưng bỏ sót nhiều câu Trung tính (Mục 7).

Độ lệch chuẩn của PhoBERT (1,10) chủ yếu đến từ lớp Trung tính: Macro-F1 của ba seed là 83,00, 83,68 và 85,16; F1-Neu dao động từ 57,9 đến 64,4. Giữ dấu câu (83,00, seed 42) hay bỏ dấu câu (82,66) cũng chỉ chênh 0,34 điểm, nhỏ hơn độ dao động giữa các seed.

### 6.2. Ablation 1: tách từ hay âm tiết

Mỗi cặp thí nghiệm chỉ khác nhau ở cột đầu vào. Với BiLSTM, phiên bản PhoW2V được chọn theo mức đầu vào. Với PhoBERT, chúng tôi dùng bản không dấu câu (`clean_word_nopunct`) làm mốc mức từ, để cặp so sánh chỉ khác nhau ở bước tách từ.

**Bảng 5.** Ablation 1 trên tập kiểm thử (%).

| Mô hình | Từ: Acc | Từ: Macro-F1 | Âm tiết: Acc | Âm tiết: Macro-F1 | ΔF1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 86,92 | 72,29 | 86,42 | 71,85 | −0,44 |
| BiLSTM + PhoW2V | 88,39 ± 0,65 | 75,08 ± 0,59 | 88,27 ± 0,45 | 75,23 ± 0,63 | +0,15 |
| PhoBERT | 93,75 | 82,66 | 92,80 | 82,10 | −0,55 |

Chênh lệch ở cả ba mô hình đều dưới 0,6 điểm. Với BiLSTM, chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed, nên không thể kết luận mức nào tốt hơn. Chúng tôi cho rằng nguyên nhân là phản hồi sinh viên ngắn và vốn từ hẹp, xoay quanh các cụm cố định như *nhiệt tình*, *dễ hiểu*:
- TF-IDF: bigram âm tiết đã bao phủ phần lớn từ ghép hai âm tiết.
- BiLSTM: mạng hồi quy tự kết hợp được các âm tiết liền kề.
- PhoBERT: dù được tiền huấn luyện trên văn bản đã tách từ, bộ tách subword BPE vẫn biểu diễn được chuỗi âm tiết. Chênh lệch rõ hơn trên tập kiểm định (88,52 so với 86,29) nhưng thu hẹp trên tập kiểm thử.

### 6.3. Ablation 2: có dấu hay không dấu

Cột không dấu được tạo bằng cách bỏ dấu cột `clean_word_nopunct`, nên mốc "có dấu" của cả ba mô hình đều là đầu vào mức từ, không dấu câu.

**Bảng 6.** Ablation 2 trên tập kiểm thử (%). BiLSTM: 3 seed; PhoBERT: 1 seed.

| Mô hình | Có dấu: Macro-F1 | Không dấu: Acc | Không dấu: Macro-F1 | ΔF1 | F1-Neu (có dấu → không dấu) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 72,29 | 86,51 | 71,84 | −0,45 | 36,0 → 35,4 |
| BiLSTM + PhoW2V | 75,08 ± 0,59 | 87,39 ± 0,86 | 73,72 ± 0,88 | −1,36 | 42,5 → 40,3 |
| PhoBERT | 82,66 | 90,11 | 77,21 | **−5,44** | 57,0 → 46,9 |

Mô hình càng dựa vào tri thức tiền huấn luyện thì càng bị ảnh hưởng khi bỏ dấu:
- **TF-IDF** tự học từ vựng từ chính tập huấn luyện. Khi bỏ dấu, vài từ khác nhau bị gộp lại, nhưng các n-gram vẫn đủ phân biệt trong một miền hẹp, nên gần như không giảm.
- **BiLSTM** cũng học từ vựng từ dữ liệu (từ điển giảm từ 3.734 xuống 3.082 token do các từ đồng dạng bị gộp), nhưng embedding khởi tạo từ PhoW2V bị lệch nghĩa. Chỉ 989 token khớp trực tiếp với PhoW2V (so với 3.172 khi có dấu). Thêm 1.760 token được ghép từ các âm tiết không dấu như *thay*, *day*, vốn là những từ có nghĩa khác trong PhoW2V. Vì vậy độ phủ danh nghĩa 89,2% che giấu việc phần lớn vector khởi tạo sai nghĩa.
- **PhoBERT** được tiền huấn luyện hoàn toàn trên văn bản có dấu. Văn bản không dấu bị tách thành các subword ít gặp và nhập nhằng (*thay* có thể là *thầy*, *thay* hoặc *thấy*). Mô hình giảm mạnh nhất, đặc biệt ở lớp Trung tính (−10,2 điểm F1).

Lưu ý rằng tập kiểm thử thật của VSFC gần như không có câu không dấu (2 câu), nên đây là thiết lập nhân tạo mô phỏng đầu vào kiểu mạng xã hội.

### 6.4. Các biến thể BiLSTM

**Bảng 7.** Các biến thể BiLSTM mức từ trên tập kiểm thử (%). † = một seed.

| Biến thể | Acc | Macro-F1 | F1-Neu |
|---|---:|---:|---:|
| PhoW2V + attention | 88,39 ± 0,65 | 75,08 ± 0,59 | 42,49 ± 2,46 |
| PhoW2V + mean pooling† | 88,53 | 74,36 | 39,90 |
| PhoW2V + max pooling† | 88,53 | 74,59 | 40,75 |
| PhoW2V + trạng thái ẩn cuối† | 88,12 | 73,97 | 39,89 |
| PhoW2V đóng băng + attention | 87,34 ± 0,39 | 75,39 ± 0,33 | 45,51 ± 0,11 |
| Embedding ngẫu nhiên + attention | 89,56 ± 0,48 | 75,93 ± 0,64 | 43,53 ± 1,37 |

- **Cách gộp chuỗi:** bốn cách gộp chênh nhau trong khoảng 1,1 điểm. Attention tốt nhất nhưng không vượt trội, phù hợp với việc câu ngắn và ít phụ thuộc xa.
- **PhoW2V không mang lại lợi ích rõ ràng:** embedding khởi tạo ngẫu nhiên đạt Macro-F1 cao hơn PhoW2V khoảng 0,85 điểm, dù cần nhiều epoch hơn (epoch tốt nhất trung bình 9,3 so với 6,7).
- **Đóng băng hay cập nhật PhoW2V cho kết quả tương đương:** 75,39 ± 0,33 so với 75,08 ± 0,59, chênh lệch nhỏ hơn độ lệch chuẩn. Bản đóng băng có F1-Neu cao hơn (45,5 so với 42,5) nhưng Accuracy thấp hơn khoảng 1 điểm. Như vậy, việc cập nhật embedding không làm mất đi lợi thế nào của PhoW2V; bản thân các vector PhoW2V không phù hợp hơn vector học từ đầu với dữ liệu này. Chúng tôi đưa ra hai giải thích:
  - PhoW2V học từ văn bản báo chí và bách khoa, khác miền với phản hồi sinh viên. Trong khi đó, với từ điển nhỏ (3,7 nghìn từ) và hơn 11 nghìn câu huấn luyện, mô hình đủ dữ liệu để học embedding phù hợp với miền từ đầu.
  - Dữ liệu chưa được chuẩn hóa vị trí dấu thanh như khuyến nghị của PhoW2V, nên một phần từ bị ánh xạ sai hoặc rơi vào nhóm khởi tạo ngẫu nhiên.

**Phân tích trọng số attention.** Mô hình tập trung vào từ mang cảm xúc và từ phủ định. Ví dụ, trong câu *"sinh_viên không tiếp_thu kịp cũng như_không hiểu gì"* (Tiêu cực, đoán đúng), từ *không* nhận trọng số 0,17, cao thứ hai trong câu. Nhiều lỗi xuất phát từ việc mô hình bám vào một từ tích cực cục bộ: câu *"… trò_chơi để dễ tiếp_thu"* (nhãn Tiêu cực) bị đoán Tích cực khi *tiếp_thu* nhận tới 0,32 trọng số.

### 6.5. Phân tích cảm xúc theo chủ đề

**Bảng 8.** Kết quả ABSA trên UIT-VSFC (%).

| Độ đo | Val | Test |
|---|---:|---:|
| Pair-F1 (chủ đề và cảm xúc cùng đúng) | 85,03 | **83,13** |
| Accuracy chủ đề | 88,76 | 87,87 |
| Macro-F1 chủ đề | 80,77 | 79,08 |
| Macro-F1 cảm xúc | 87,39 | 81,22 |
| Macro-F1 trung bình theo chủ đề (4 trạng thái) | 68,09 | 62,78 |

Mỗi câu có đúng một cặp nhãn và mô hình cũng dự đoán đúng một cặp. Vì vậy precision, recall và F1 tính trên các cặp bằng nhau, và bằng tỉ lệ câu đoán đúng cả chủ đề lẫn cảm xúc.

- **Chủ đề:** mô hình nhận ra đúng chủ đề cho 87,9% số câu.
- **Theo từng chủ đề:** Macro-F1 trên 4 trạng thái đạt 74,1 với *lecturer*, 62,9 với *program*, nhưng chỉ 57,2 với *facility* và 57,0 với *others*. Hai chủ đề sau có ít dữ liệu, và *others* là nhóm "còn lại" không có đặc trưng từ vựng rõ ràng.
- **So với PhoBERT chỉ phân loại cảm xúc:** Macro-F1 cảm xúc của mô hình đa nhiệm (81,22) thấp hơn PhoBERT riêng lẻ cùng seed (83,00) khoảng 1,8 điểm. Đây là cái giá của việc dự đoán thêm chủ đề với cùng một encoder.

## 7. Phân tích lỗi

Phân tích dựa trên dự đoán của ba mô hình chính (seed 42) trên 3.166 câu kiểm thử. Mã nguồn ở `src/utils/error_analysis.py` và `notebooks/02_error_analysis.ipynb`.

![Confusion matrix chuẩn hóa theo hàng của ba mô hình](figures/confusion_matrices.png)

**Hình 1.** Confusion matrix chuẩn hóa theo hàng (hàng: nhãn thật; cột: nhãn dự đoán).

**Lớp Trung tính là điểm nghẽn chính.** Với PhoBERT, chỉ 51,5% câu Trung tính được đoán đúng; 29,9% bị đoán thành Tích cực và 18,6% thành Tiêu cực. Có 119 câu cả ba mô hình cùng đoán sai, trong đó 51 câu là Trung tính, tức gần một phần ba số câu Trung tính của tập kiểm thử. Nhiều câu Trung tính mang tính mô tả nhưng chứa từ khen, ví dụ *"dạy kỹ các phần quan trọng ."*, *"làm được nhiều bài tập ."*. Ranh giới giữa các câu này và nhận xét tích cực vốn không rõ ràng.

**Bảng 9.** Tỉ lệ lỗi (%) theo nhóm câu.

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

Từ Bảng 9:
- **Câu hai vế khen–chê** có tỉ lệ lỗi gấp 1,9–2,5 lần câu thường. Mô hình phải quyết định vế nào chiếm ưu thế, trong khi chính nhãn gốc cũng không nhất quán. Ví dụ:
  - *"vui tính , tận tình chỉ dạy , nhưng nhiều nội dung giảng chưa kỹ và khó hiểu ."* có nhãn Tích cực, theo vế trước; PhoBERT đoán Tiêu cực.
  - *"bài tập thầy đưa ra cho lớp hơi khó , nhưng quá đó giúp chúng em rèn luyện tư duy thuật toán ."* có nhãn Tiêu cực, theo vế trước; PhoBERT đoán Tích cực.
- **Câu ngắn** có ít ngữ cảnh nên khó hơn.
- **Chủ đề *others*** khó nhất vì có tỉ lệ câu Trung tính cao (28%). Chủ đề *facility* dễ nhất vì gần như toàn bộ là Tiêu cực.

**PhoBERT hơn hai mô hình cơ sở ở đâu.** Có 111 câu PhoBERT đoán đúng trong khi cả TF-IDF và BiLSTM đều sai, gồm 41 câu Tiêu cực, 20 Trung tính và 50 Tích cực. Nhiều câu cần hiểu ngữ cảnh thay vì từ khóa, ví dụ *"thi cuối kỳ đến và chúng em chưa học được hết môn mạng , không có buổi ôn tập , không có đề cương ."* hay *"không có , giáo viên dạy rất ổn !"*. Ngược lại, chỉ 50 câu TF-IDF đúng mà PhoBERT sai.

**Nhiễu nhãn.** Một phần đáng kể lỗi "tự tin" của PhoBERT (xác suất ≥ 0,98) nhiều khả năng do nhãn gốc sai, ví dụ:

| Câu | Nhãn gốc | PhoBERT |
|---|---|---|
| dạy dễ hiểu , không bị rối . | Tiêu cực | Tích cực |
| làm bài giảng sinh động . | Tiêu cực | Tích cực |
| giảng viên chia thành nhiều nhóm để sinh viên thảo luận có hiệu quả . | Tiêu cực | Tích cực |
| cách dạy của thầy rất có vấn đề . | Tích cực | Tiêu cực |
| thầy không up slide bài giảng lên website môn học . | Tích cực | Tiêu cực |

Những câu này cho thấy trần hiệu năng thực tế trên VSFC thấp hơn 100%, và một phần lỗi còn lại không thể khắc phục chỉ bằng mô hình mạnh hơn.

**Mỉa mai, teencode, không dấu.** Chúng tôi lọc các câu này bằng luật đơn giản (từ khóa mỉa mai, từ điển teencode, câu không có chữ mang dấu). Tập kiểm thử chỉ có 4, 3 và 2 câu tương ứng, quá ít để kết luận. UIT-VSFC là văn bản tương đối trang trọng; vì vậy ảnh hưởng của việc bỏ dấu được đo bằng thiết lập nhân tạo ở Ablation 2.

## 8. Demo

Demo web xây dựng bằng Gradio (`app.py`) gồm hai tab:

1. **Phân loại cảm xúc:** nhập một câu tiếng Việt, mô hình PhoBERT trả về phân phối xác suất trên ba lớp.
2. **Theo chủ đề (ABSA):** nhập phản hồi, mô hình trả về chủ đề được nhắc tới, cảm xúc và độ tin cậy.

Câu nhập vào được xử lý bằng đúng hàm tiền xử lý đã dùng khi tạo dữ liệu huấn luyện (`clean_word_keep_punct`), nên mô hình nhận đầu vào cùng phân phối với lúc học.

**Thử trực tuyến:** khi trình bày, nhóm chạy `python app.py --share`. Gradio tạo một link công khai dạng `https://<mã>.gradio.live` trỏ tới máy đang chạy demo. Giảng viên mở link trên máy hoặc điện thoại của mình để tự nhập câu và thử, không cần cài đặt hay đăng nhập. Link chỉ hoạt động khi máy chạy demo còn bật, tối đa 1 tuần; mỗi lần chạy lại sẽ sinh link mới.

Demo dùng đúng các checkpoint được đánh giá trong báo cáo (PhoBERT seed 42: Macro-F1 83,00; ABSA: pair-F1 83,13). Trọng số hai mô hình được công bố tại https://huggingface.co/HQH56/phobert-base-v2-vsfc dưới dạng safetensors, kèm tokenizer. Chúng tôi đã kiểm tra rằng xác suất dự đoán từ bản này trùng khớp với checkpoint gốc.

**Chạy trên máy:**

```bash
pip install -r requirements.txt
hf auth login            # vinai/phobert-base-v2 là repo gated trên HuggingFace
python app.py            # mở http://127.0.0.1:7860
python app.py --share    # thêm link công khai tạm thời *.gradio.live
```

**Gợi ý câu thử:**

| Câu | Mục đích |
|---|---|
| Giảng viên dạy rất dễ hiểu và nhiệt tình. | Câu tích cực điển hình |
| Phòng học nóng quá, quạt thì hỏng hết. | Tiêu cực, chủ đề cơ sở vật chất |
| Hay thật đấy, đăng ký môn mà web sập cả ngày. | Mỉa mai (mô hình đoán đúng Tiêu cực) |
| thay day rat de hieu va nhiet tinh | Văn bản không dấu |
| Bài giảng bình thường, không có gì đặc biệt. | Câu Trung tính (mô hình đoán sai thành Tiêu cực, minh họa Mục 7) |
| Cô dạy ok, slide đầy đủ nhưng phòng máy hay bị lỗi :( | Câu nhắc hai chủ đề (ABSA chỉ trả về một chủ đề, xem Mục 9) |

## 9. Kết luận

Trên UIT-VSFC, PhoBERT-base-v2 vượt rõ hai mô hình cơ sở (Macro-F1 83,94 so với 75,08 và 72,29), chủ yếu nhờ nhận diện tốt hơn lớp Trung tính và câu hai vế. Tách từ gần như không ảnh hưởng tới cả ba mô hình trên dữ liệu ngắn và hẹp miền này. Ngược lại, văn bản không dấu làm PhoBERT giảm mạnh, cho thấy khi triển khai trên dữ liệu mạng xã hội cần bước khôi phục dấu hoặc huấn luyện thêm trên văn bản không dấu. Mô hình đa nhiệm cho phép dự đoán đồng thời chủ đề và cảm xúc, chỉ đánh đổi khoảng 1,8 điểm Macro-F1 cảm xúc.

**Hạn chế:**
- Các lượt ablation của PhoBERT chỉ chạy một seed, trong khi ba seed của mô hình chính dao động tới 2,2 điểm Macro-F1.
- Tập kiểm định chỉ có 73 câu Trung tính, nên tiêu chí dừng sớm theo Macro-F1 kiểm định dao động mạnh.
- Chúng tôi tách từ bằng PyVi thay vì RDRSegmenter (VnCoreNLP) như khuyến nghị của PhoBERT.
- Chưa tìm kiếm siêu tham số; mọi mô hình dùng cấu hình mặc định phổ biến.
- ABSA trên VSFC chỉ có một chủ đề mỗi câu; chế độ đa khía cạnh cho UIT-ViSFD đã cài đặt nhưng chưa thí nghiệm.
- Thí nghiệm về teencode trong kế hoạch chưa thực hiện, vì tập kiểm thử gần như không có teencode.

**Hướng phát triển:**
- Dùng RDRSegmenter cho PhoBERT.
- Xử lý lớp Trung tính bằng focal loss hoặc tăng cường dữ liệu.
- Rà soát nhiễu nhãn.
- Huấn luyện trên dữ liệu trộn có dấu và không dấu.
- Thí nghiệm ABSA đa khía cạnh trên UIT-ViSFD.

## Phân công công việc

| Thành viên | Công việc | Tỉ lệ |
|---|---|:---:|
| Thành viên 1 | Pipeline tiền xử lý (`cleaner.py`, từ điển teencode/emoji), xuất bộ dữ liệu chuẩn, EDA; TF-IDF + LR; Ablation 2 | 33,3% |
| Thành viên 2 | Từ điển và nạp PhoW2V; cài đặt BiLSTM (masking, attention và các cách gộp); Ablation 1 trên cả ba mô hình; script `train.py` / `evaluate.py` | 33,3% |
| Thành viên 3 | Tinh chỉnh PhoBERT; mở rộng ABSA đa nhiệm; phân tích lỗi; demo Gradio | 33,3% |

## Tái lập kết quả

```bash
python data/prepare_dataset.py                                  # data/processed/{train,val,test}.csv
python train.py --model lr --text-mode word                     # TF-IDF (word | syllable | no_accent)
python train.py --model bilstm --seeds 42 43 44                 # BiLSTM + PhoW2V
python train.py --model bilstm --text-col clean_syllable --tag syllable --seeds 42 43 44
python train.py --model bilstm --text-col clean_no_accent --tag noaccent --seeds 42 43 44
python train.py --model bilstm --freeze-embeddings --tag frozen --seeds 42 43 44
python train.py --model bilstm --no-pretrained --tag random --seeds 42 43 44
python train.py --model phobert --seeds 42 43 44                # cần GPU
python -m src.models.absa_model                                 # ABSA, cần GPU
python evaluate.py --latex --all                                # tổng hợp toàn bộ bảng
python deploy/export_model.py && python deploy/push_to_hub.py   # đưa trọng số lên HuggingFace Hub
```

Kết quả từng lượt chạy (cấu hình, độ đo, lịch sử huấn luyện) được lưu ở `logs/<tên>_metrics.json`. Dự đoán trên tập kiểm thử được lưu ở `logs/<tên>_test_preds.csv`.

## Tài liệu tham khảo

- Bahdanau, D., Cho, K., and Bengio, Y. 2015. Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR 2015*.
- Caruana, R. 1997. Multitask Learning. *Machine Learning*, 28(1):41–75.
- Graves, A. and Schmidhuber, J. 2005. Framewise Phoneme Classification with Bidirectional LSTM and Other Neural Network Architectures. *Neural Networks*, 18(5–6):602–610.
- Hochreiter, S. and Schmidhuber, J. 1997. Long Short-Term Memory. *Neural Computation*, 9(8):1735–1780.
- Kingma, D. P. and Ba, J. 2015. Adam: A Method for Stochastic Optimization. *ICLR 2015*.
- Liu, Y., Ott, M., Goyal, N., et al. 2019. RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv:1907.11692*.
- Loshchilov, I. and Hutter, F. 2019. Decoupled Weight Decay Regularization. *ICLR 2019*.
- Luc Phan, L., Pham, P. H., Nguyen, K. T.-T., et al. 2021. SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence. *KSEM 2021*.
- Nguyen, A. T., Dao, M. H., and Nguyen, D. Q. 2020a. A Pilot Study of Text-to-SQL Semantic Parsing for Vietnamese. *Findings of EMNLP 2020*.
- Nguyen, D. Q. and Nguyen, A. T. 2020. PhoBERT: Pre-trained Language Models for Vietnamese. *Findings of EMNLP 2020*.
- Nguyen, K. V., Nguyen, V. D., Nguyen, P. X. V., Truong, T. T. H., and Nguyen, N. L.-T. 2018. UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis. *KSE 2018*.
- Pontiki, M., Galanis, D., Pavlopoulos, J., et al. 2014. SemEval-2014 Task 4: Aspect Based Sentiment Analysis. *SemEval 2014*.
