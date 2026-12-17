"""Data loading for GoEmotions (Reddit comments) and DailyDialog (conversations).

Both are mapped to the same 7-class label set (see labels.py), which lets us
ask a simple research question: does a model trained on social-media comments
transfer to emotion in everyday conversation?
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from .labels import DAILYDIALOG_ID2LABEL, LABEL2ID

RAW_DIR = Path("data/raw")
GOEMOTIONS_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "master/goemotions/data/{name}"
)


def _download(name: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / name
    if not path.exists():
        resp = requests.get(GOEMOTIONS_URL.format(name=name), timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def load_goemotions(split: str) -> pd.DataFrame:
    """Load a GoEmotions split ("train", "dev" or "test") as single-label data.

    Fine-grained labels are mapped to Ekman categories. Comments whose labels
    map to more than one category are dropped, so every example has exactly
    one gold label. This is a deliberate simplification; it is reported in the
    README together with how many examples it removes.
    """
    emotions = _download("emotions.txt").read_text().split()
    ekman = json.loads(_download("ekman_mapping.json").read_text())
    fine2coarse = {fine: coarse for coarse, fines in ekman.items() for fine in fines}
    fine2coarse["neutral"] = "neutral"

    df = pd.read_csv(
        _download(f"{split}.tsv"), sep="\t", header=None,
        names=["text", "label_ids", "id"], quoting=3,
    )
    coarse = df["label_ids"].astype(str).str.split(",").apply(
        lambda ids: {fine2coarse[emotions[int(i)]] for i in ids}
    )
    keep = coarse.apply(len) == 1
    out = pd.DataFrame({
        "text": df.loc[keep, "text"].values,
        "label": coarse[keep].apply(lambda s: next(iter(s))).values,
    })
    out["label_id"] = out["label"].map(LABEL2ID)
    out.attrs["dropped_multilabel"] = int((~keep).sum())
    return out.reset_index(drop=True)


def dailydialog_to_frame(dialogs: list[list[str]], emotions: list[list[int]],
                         context_turns: int = 0) -> pd.DataFrame:
    """Flatten DailyDialog conversations into one row per utterance.

    With context_turns > 0, the previous turns are kept in a separate column
    so models can use conversational context.
    """
    rows = []
    for d_idx, (turns, labels) in enumerate(zip(dialogs, emotions)):
        turns = [t.strip() for t in turns]
        for t_idx, (utt, lab) in enumerate(zip(turns, labels)):
            ctx = turns[max(0, t_idx - context_turns):t_idx] if context_turns else []
            rows.append({
                "dialog_id": d_idx,
                "turn": t_idx,
                "context": " </s> ".join(ctx),
                "text": utt,
                "label": DAILYDIALOG_ID2LABEL[int(lab)],
            })
    df = pd.DataFrame(rows)
    df["label_id"] = df["label"].map(LABEL2ID)
    return df


def load_dailydialog_txt(root: str | Path, split: str) -> tuple[list[list[str]], list[list[int]]]:
    """Read DailyDialog in its original release format.

    Expects ``dialogues_{split}.txt`` (turns separated by ``__eou__``) and
    ``dialogues_emotion_{split}.txt`` (one label per turn) in ``root``.
    """
    root = Path(root)
    texts = (root / f"dialogues_{split}.txt").read_text(encoding="utf-8").strip().split("\n")
    labels = (root / f"dialogues_emotion_{split}.txt").read_text().strip().split("\n")
    dialogs, emotions = [], []
    for line, labs in zip(texts, labels):
        turns = [t.strip() for t in line.split("__eou__") if t.strip()]
        labs = [int(x) for x in labs.split()]
        if len(turns) != len(labs):
            raise ValueError(f"turn/label mismatch in {split}: {len(turns)} vs {len(labs)}")
        dialogs.append(turns)
        emotions.append(labs)
    return dialogs, emotions


def load_dailydialog(split: str, context_turns: int = 0) -> pd.DataFrame:
    """Load a DailyDialog split ("train", "validation" or "test").

    Uses the Parquet export on the Hugging Face Hub, which works with recent
    versions of `datasets` that no longer run loading scripts. If the
    environment variable DAILYDIALOG_DIR points to the original release
    files, those are read instead (same dialogues, same labels).
    """
    import os

    if os.environ.get("DAILYDIALOG_DIR"):
        dialogs, emotions = load_dailydialog_txt(os.environ["DAILYDIALOG_DIR"], split)
        return dailydialog_to_frame(dialogs, emotions, context_turns)

    from datasets import load_dataset

    ds = load_dataset("li2017dailydialog/daily_dialog",
                      revision="refs/convert/parquet", split=split)
    return dailydialog_to_frame(ds["dialog"], ds["emotion"], context_turns)


def load(dataset: str, split: str, context_turns: int = 0) -> pd.DataFrame:
    if dataset == "goemotions":
        split = {"validation": "dev"}.get(split, split)
        return load_goemotions(split)
    if dataset == "dailydialog":
        split = {"dev": "validation"}.get(split, split)
        return load_dailydialog(split, context_turns)
    raise ValueError(f"Unknown dataset: {dataset}")
