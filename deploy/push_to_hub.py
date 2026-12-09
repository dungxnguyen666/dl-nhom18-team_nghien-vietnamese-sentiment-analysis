"""Đưa mô hình đã xuất lên HuggingFace Hub (cần `hf auth login`).

    python deploy/export_model.py
    python deploy/push_to_hub.py
"""
import argparse

from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export-dir", default="models/checkpoints/hub_export")
    p.add_argument("--model-repo", default="HQH56/phobert-base-v2-vsfc")
    args = p.parse_args()

    api = HfApi()
    api.create_repo(args.model_repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(repo_id=args.model_repo, folder_path=args.export_dir,
                      commit_message="Upload fine-tuned PhoBERT checkpoints")
    print("Model:", f"https://huggingface.co/{args.model_repo}")


if __name__ == "__main__":
    main()
