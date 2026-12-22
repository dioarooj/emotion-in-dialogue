"""Train the from-scratch TextCNN on DailyDialog and export it for serving.

    DAILYDIALOG_DIR=/path/to/dailydialog python -m serve.export

Writes serve/model/:
  emotion_textcnn.onnx   the network (dynamic batch, fixed length 50)
  vocab.json             the word list (index = token id)
  meta.json              labels, test scores, reference statistics for monitoring

The reference statistics are the predicted-label distribution and the mean
confidence on the DailyDialog validation split. The drift monitor in the
service compares live traffic with them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.data import load
from src.labels import LABELS
from src.scratch.train import MAX_LEN, predict, train_one
from src.scratch.vocab import Vocab

OUT = Path("serve/model")


def _oov_share(text: str, vocab: Vocab) -> float:
    ids = vocab.encode(text, MAX_LEN)
    ids = [i for i in ids if i != 0]
    return sum(i == 1 for i in ids) / len(ids) if ids else 0.0


def probs(model, x, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.softmax(model(x[i:i + batch]), -1))
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()
    args.model = "cnn"

    tr, dv, te = (load("dailydialog", s) for s in ("train", "validation", "test"))
    vocab = Vocab(tr["text"].tolist())
    enc = lambda df: vocab.batch(df["text"].tolist(), MAX_LEN)  # noqa: E731
    data = {"vocab_size": len(vocab),
            "train": (enc(tr), torch.tensor(tr["label_id"].values)),
            "dev": (enc(dv), torch.tensor(dv["label_id"].values))}
    model, history = train_one(args, args.seed, data)
    model.eval()

    ids = list(range(len(LABELS)))
    p_te = predict(model, enc(te))
    test = {"accuracy": float((p_te == te["label_id"].values).mean()),
            "macro_f1": float(f1_score(te["label_id"], p_te, labels=ids, average="macro", zero_division=0)),
            "macro_f1_emotions": float(f1_score(te["label_id"], p_te, labels=ids[1:], average="macro",
                                                zero_division=0))}
    pv = probs(model, enc(dv))
    ref_dist = np.bincount(pv.argmax(1), minlength=len(LABELS)) / len(pv)
    ref_oov = float(np.mean([_oov_share(t, vocab) for t in dv["text"]]))

    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT / "emotion_textcnn.onnx"
    dummy = torch.zeros(2, MAX_LEN, dtype=torch.long)
    torch.onnx.export(model, dummy, onnx_path, input_names=["token_ids"], output_names=["logits"],
                      dynamic_axes={"token_ids": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    (OUT / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        sha = "unknown"
    meta = {
        "model": "scratch-cnn", "train": "dailydialog", "seed": args.seed, "epochs": args.epochs,
        "labels": LABELS, "max_len": MAX_LEN, "vocab_size": len(vocab),
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_dailydialog": {k: round(v, 4) for k, v in test.items()},
        "reference": {"split": "dailydialog validation", "n": int(len(pv)),
                      "label_distribution": [round(float(x), 5) for x in ref_dist],
                      "mean_confidence": round(float(pv.max(1).mean()), 5),
                      "oov_rate": round(ref_oov, 5)},
        "history": history,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:16],
        "built_from_commit": sha,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))

    # The exported graph must match PyTorch on real inputs.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = enc(te.head(256))
    diff = np.abs(sess.run(None, {"token_ids": x.numpy()})[0] - model(x).detach().numpy()).max()
    print(f"test macro-F1 {test['macro_f1']:.4f}, emotions-only {test['macro_f1_emotions']:.4f}; "
          f"ONNX max |diff| {diff:.2e}; {onnx_path.stat().st_size / 1e6:.1f} MB")
    assert diff < 1e-4


if __name__ == "__main__":
    main()
