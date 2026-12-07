"""Upload a trained model and its model card to the Hugging Face Hub.

    from huggingface_hub import login; login()      # paste a token with "write" access
    python -m src.push_to_hub --repo-id YOUR-HF-USERNAME/emotion-in-dialogue
"""
import argparse

from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--repo-id", required=True, help="e.g. your-username/emotion-in-dialogue")
ap.add_argument("--model-dir", default="models/distilroberta-base_train-dailydialog_ctx2/best")
args = ap.parse_args()

AutoModelForSequenceClassification.from_pretrained(args.model_dir).push_to_hub(args.repo_id)
AutoTokenizer.from_pretrained(args.model_dir).push_to_hub(args.repo_id)

card = open("MODEL_CARD.md").read().replace("YOUR-HF-USERNAME/emotion-in-dialogue", args.repo_id)
HfApi().upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                    repo_id=args.repo_id, commit_message="Add model card")
print(f"Done: https://huggingface.co/{args.repo_id}")
