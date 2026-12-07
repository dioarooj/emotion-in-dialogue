"""Experiment 1: TF-IDF + logistic regression baseline.

Trains on one dataset and evaluates in-domain and cross-domain.

    python -m src.baseline --train goemotions
    python -m src.baseline --train dailydialog
"""
from __future__ import annotations

import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .data import load
from .metrics import evaluate

DATASETS = ["goemotions", "dailydialog"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=DATASETS, default="goemotions")
    ap.add_argument("--eval", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train = load(args.train, "train")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed),
    )
    model.fit(train["text"], train["label_id"])

    for name in args.eval:
        test = load(name, "test")
        preds = model.predict(test["text"])
        evaluate(test["label_id"], preds, f"tfidf_train-{args.train}_test-{name}",
                 extra={"model": "tfidf+logreg", "train": args.train, "test": name})


if __name__ == "__main__":
    main()
