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
SEEDABLE = {"bilstm", "phobert", "absa"}


def build_commands(model, seeds, passthrough):
    base = [sys.executable, "-m", MODULES[model]]
    if not seeds:
        return [base + passthrough]
    if model not in SEEDABLE:
        raise SystemExit(f"--seeds không áp dụng cho mô hình '{model}'.")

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
    p = argparse.ArgumentParser(
        description="Train a model; unknown arguments are passed to the model module.",
        epilog="examples:\n"
               "  python train.py --model lr --text-mode word\n"
               "  python train.py --model bilstm --text-col clean_syllable --tag syllable\n"
               "  python train.py --model bilstm --seeds 42 43 44\n"
               "  python train.py --model phobert --text-col clean_syllable --tag syllable",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODULES))
    p.add_argument("--seeds", type=int, nargs="+")
    args, passthrough = p.parse_known_args()

    cmds = build_commands(args.model, args.seeds, passthrough)
    for i, cmd in enumerate(cmds, 1):
        print(f"\n[{i}/{len(cmds)}] {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        code = subprocess.call(cmd)
        if code != 0:
            sys.exit(f"Lệnh {i} lỗi (exit code {code}).")
        print(f"[{i}/{len(cmds)}] xong sau {(time.time() - t0) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
