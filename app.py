"""Demo thời gian thực bằng Gradio (TV3).

    python app.py                                   # dùng models/checkpoints/phobert.pt (+ absa.pt nếu có)
    python app.py --ckpt models/checkpoints/phobert.pt --absa-ckpt models/checkpoints/absa.pt --share

Tab 1: phân loại 3 lớp kèm xác suất. Tab 2 (chỉ hiện khi có checkpoint ABSA): cặp (khía cạnh, cảm xúc).
"""
import argparse
import re
from pathlib import Path

import gradio as gr

from src.models.phobert import get_device, load_for_inference, predict_texts
from src.utils.sentiment_utils import ASPECT_STATES

VI_LABELS = ["Tiêu cực", "Trung tính", "Tích cực"]
VI_STATES = {"None": "", "Negative": "Tiêu cực", "Neutral": "Trung tính", "Positive": "Tích cực"}
VI_TOPICS = {"lecturer": "Giảng viên", "program": "Chương trình đào tạo", "facility": "Cơ sở vật chất",
             "others": "Khác"}
EXAMPLES = [
    "Giảng viên dạy rất dễ hiểu và nhiệt tình.",
    "Phòng học nóng quá, quạt thì hỏng hết.",
    "Bài giảng bình thường, không có gì đặc biệt.",
    "Thầy dạy hay nhưng bài tập nhiều quá.",
    "Hay thật đấy, đăng ký môn mà web sập cả ngày.",
    "thay day rat de hieu nhung bai tap hoi nhieu",     # không dấu (Ablation 2)
]


def build_preprocessor():
    """Phải GIỐNG HỆT cách tạo cột clean_word_keep_punct lúc huấn luyện, nếu không mô hình nhận
    đầu vào khác với lúc học. Ưu tiên hàm của TV1 trong src/preprocessing/cleaner.py (sửa tên hàm ở đây
    cho khớp); không có thì dùng bản tối thiểu: chuẩn hóa khoảng trắng + tách từ PyVi."""
    try:
        from src.preprocessing import cleaner
        for fn_name in ("clean_word_keep_punct", "clean_keep_punct", "preprocess_phobert"):
            fn = getattr(cleaner, fn_name, None)
            if callable(fn):
                print(f"Tiền xử lý: dùng cleaner.{fn_name}")
                return fn
    except ImportError:
        pass
    print("CẢNH BÁO: dùng tiền xử lý tối thiểu (PyVi). Hãy nối với cleaner.py của TV1.")
    from pyvi import ViTokenizer
    return lambda t: ViTokenizer.tokenize(re.sub(r"\s+", " ", str(t)).strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/checkpoints/phobert.pt")
    p.add_argument("--absa-ckpt", default="models/checkpoints/absa.pt")
    p.add_argument("--share", action="store_true")
    args = p.parse_args()

    device = get_device()
    preprocess = build_preprocessor()
    model, tok, cfg = load_for_inference(args.ckpt, device)

    absa = None
    if Path(args.absa_ckpt).exists():
        from src.models.absa_model import load_absa_for_inference, predict_aspects
        absa = load_absa_for_inference(args.absa_ckpt, device)

    def classify(text):
        if not text or not text.strip():
            return {}
        probs = predict_texts(model, tok, [preprocess(text)], device, cfg["max_length"])[0]
        return {VI_LABELS[i]: float(probs[i]) for i in range(3)}

    def analyze_aspects(text):
        if absa is None or not text or not text.strip():
            return []
        a_model, a_tok, a_cfg = absa
        pred, probs = predict_aspects(a_model, a_tok, a_cfg, [preprocess(text)], device)
        rows = [[VI_TOPICS.get(asp, asp), VI_STATES[ASPECT_STATES[int(s)]], round(float(probs[0, j, int(s)]), 3)]
                for j, (asp, s) in enumerate(zip(a_cfg["aspects"], pred[0])) if int(s) > 0]
        return rows or [["(không phát hiện khía cạnh nào)", "", ""]]

    with gr.Blocks(title="Phân tích cảm xúc tiếng Việt - Nhóm 18") as demo:
        gr.Markdown("# Phân tích cảm xúc văn bản tiếng Việt\nNhóm 18 - PhoBERT (vinai/phobert-base-v2)")
        with gr.Tab("Phân loại cảm xúc"):
            inp = gr.Textbox(label="Nhập câu tiếng Việt", lines=3)
            out = gr.Label(label="Kết quả", num_top_classes=3)
            analyze_btn = gr.Button("Phân tích", variant="primary")
            # Nhấn nút hoặc Enter đều phân tích câu hiện tại
            analyze_btn.click(
                fn=classify,
                inputs=inp,
                outputs=out
            )
            inp.submit(
                fn=classify,
                inputs=inp,
                outputs=out
            )
            # Xóa kết quả cũ khi người dùng nhập câu mới
            inp.input(
                fn=lambda: {},
                inputs=None,
                outputs=out
            )
            gr.Examples(EXAMPLES, inputs=inp)
        if absa is not None:
            with gr.Tab("Theo chủ đề (ABSA)"):
                inp2 = gr.Textbox(label="Nhập phản hồi", lines=3)
                table = gr.Dataframe(
                    headers=["Chủ đề / khía cạnh", "Cảm xúc", "Độ tin cậy"],
                    interactive=False
                )
                analyze_btn2 = gr.Button("Phân tích khía cạnh", variant="primary")
                analyze_btn2.click(
                    fn=analyze_aspects,
                    inputs=inp2,
                    outputs=table
                )
                # Xóa bảng kết quả cũ khi nhập câu mới
                inp2.input(
                    fn=lambda: [],
                    inputs=None,
                    outputs=table
                )
                gr.Examples(EXAMPLES[:4], inputs=inp2)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
