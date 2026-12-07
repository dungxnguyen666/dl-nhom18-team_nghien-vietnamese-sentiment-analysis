"""CLI huấn luyện chung cho cả nhóm: gọi đúng module của từng mô hình, hỗ trợ chạy nhiều seed.

Mọi tham số không thuộc train.py được chuyển nguyên cho module mô hình.

Ví dụ (chạy từ thư mục gốc repo):
    python train.py --model lr --text-mode word
    python train.py --model bilstm
    python train.py --model bilstm --text-col clean_syllable --tag syllable
    python train.py --model bilstm --seeds 42 43 44                       # -> bilstm_s42, _s43, _s44
    python train.py --model bilstm --text-col clean_syllable --tag syllable --seeds 42 43 44
    python train.py --model phobert --text-col clean_syllable --tag syllable
    python train.py --model absa

Kết quả mỗi lần chạy: logs/<tên>_test_preds.csv (+ _metrics.json). Tổng hợp bảng: python evaluate.py
"""
import argparse
import subprocess
import sys
import time

MODULES = {
    "lr": "src.models.baseline_lr",
    "bilstm": "src.models.bilstm",
    "phobert": "src.models.phobert",
    "absa": "src.models.absa_model",
}
SEEDABLE = {"bilstm", "phobert", "absa"}  # LR (liblinear/lbfgs) gần như tất định, không cần nhiều seed


def build_commands(model, seeds, passthrough):
    base = [sys.executable, "-m", MODULES[model]]
    if not seeds:
        return [base + passthrough]
    if model not in SEEDABLE:
        raise SystemExit(f"--seeds không áp dụng cho mô hình '{model}'.")

    # Tách --tag khỏi passthrough để gắn hậu tố _s<seed> vào tên lần chạy
    tag_parser = argparse.ArgumentParser(add_help=False)
    tag_parser.add_argument("--tag", default="")
    tag_parser.add_argument("--seed")
    known, rest = tag_parser.parse_known_args(passthrough)
    cmds = []
    for s in seeds:
        tag = f"{known.tag}_s{s}" if known.tag else f"s{s}"
        cmds.append(base + rest + ["--seed", str(s), "--tag", tag])
    return cmds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODULES))
    p.add_argument("--seeds", type=int, nargs="+", help="chạy lặp với nhiều seed (vd. 42 43 44)")
    args, passthrough = p.parse_known_args()

    cmds = build_commands(args.model, args.seeds, passthrough)
    for i, cmd in enumerate(cmds, 1):
        print(f"\n{'=' * 80}\n[{i}/{len(cmds)}] {' '.join(cmd[1:])}\n{'=' * 80}", flush=True)
        t0 = time.time()
        code = subprocess.call(cmd)
        if code != 0:
            sys.exit(f"❌ Lệnh {i} lỗi (exit code {code}), dừng lại.")
        print(f"✅ Xong lệnh {i}/{len(cmds)} sau {(time.time() - t0) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
