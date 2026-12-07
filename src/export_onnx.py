"""Export the fine-tuned model to ONNX so it can run in the browser (transformers.js).

Writes onnx/model.onnx and an int8 onnx/model_quantized.onnx (~4x smaller),
then, with --repo-id, uploads them into the model's Hub repo where
transformers.js looks for them.

    python -m src.export_onnx --repo-id YOUR-HF-USERNAME/emotion-in-dialogue
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(model_dir: str, out_dir: Path) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.ones(1, 16, dtype=torch.long)
    axes = {0: "batch", 1: "sequence"}
    torch.onnx.export(
        LogitsOnly(model).eval(), (dummy, dummy), str(out_dir / "model.onnx"),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(out_dir / "model.onnx"), str(out_dir / "model_quantized.onnx"),
                     weight_type=QuantType.QUInt8)
    for f in ("model.onnx", "model_quantized.onnx"):
        print(f"{f}: {(out_dir / f).stat().st_size / 1e6:.0f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", help="Hub model repo to load from and upload to")
    ap.add_argument("--model-dir", help="Local model folder (default: download --repo-id)")
    ap.add_argument("--out-dir", default="onnx")
    args = ap.parse_args()
    out = Path(args.out_dir)
    export(args.model_dir or args.repo_id, out)
    if args.repo_id:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=str(out), path_in_repo="onnx",
                              repo_id=args.repo_id, commit_message="Add ONNX weights for transformers.js")
        print(f"Uploaded to https://huggingface.co/{args.repo_id}/tree/main/onnx")


if __name__ == "__main__":
    main()
