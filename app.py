"""Gradio demo: type an utterance (and optionally the previous turn).

    python app.py --model models/distilroberta-base_train-dailydialog_ctx2/best

The same file works as a Hugging Face Space once the model is pushed to the Hub.
"""
import argparse

import gradio as gr
from transformers import pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/distilroberta-base_train-dailydialog_ctx2/best")
args = ap.parse_args()
clf = pipeline("text-classification", model=args.model, top_k=None)


def predict(previous_turn: str, utterance: str):
    inputs = {"text": previous_turn, "text_pair": utterance} if previous_turn.strip() else utterance
    scores = clf(inputs)
    scores = scores[0] if isinstance(scores[0], list) else scores
    return {s["label"]: float(s["score"]) for s in scores}


gr.Interface(
    fn=predict,
    inputs=[gr.Textbox(label="Previous turn (optional)"), gr.Textbox(label="Utterance")],
    outputs=gr.Label(num_top_classes=7),
    title="Emotion in dialogue",
    description="Predicts one of 7 emotions (Ekman + neutral) for a conversational utterance.",
    examples=[["I failed my driving test again.", "Oh no, I'm so sorry to hear that."],
              ["", "You did WHAT with my car?!"]],
).launch()
