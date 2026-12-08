---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert/distilroberta-base
datasets:
  - li2017dailydialog/daily_dialog
tags:
  - emotion
  - dialogue
  - human-robot-interaction
metrics:
  - f1
---

# DistilRoBERTa for emotion in dialogue (with context)

Classifies the emotion of an utterance in a conversation into 7 classes: neutral, anger, disgust, fear, joy, sadness, surprise. It can optionally use the previous turn(s) as context.

Fine-tuned from `distilroberta-base` on DailyDialog with the previous two turns as context. Code, all experiments and analysis: https://github.com/dioarooj/emotion-in-dialogue

## Results (DailyDialog test set, 7,740 utterances)

| Metric | Score |
|---|---|
| Accuracy | 0.778 |
| Macro-F1 (7 classes) | 0.422 |
| Macro-F1 (6 emotions, excluding neutral) | 0.348 |

Per-class F1: neutral 0.87, joy 0.59, anger 0.34, surprise 0.33, disgust 0.30, sadness 0.30, fear 0.23.

## How to use

```python
from transformers import pipeline

clf = pipeline("text-classification", model="Aro231/emotion-in-dialogue", top_k=None)

# Utterance only
clf("You did WHAT with my car?!")

# With the previous turn as context
clf({"text": "I failed my driving test again.", "text_pair": "Oh no, I'm so sorry to hear that."})
```

## Training

3 epochs, learning rate 3e-5, batch size 32, 10% warm-up, class-weighted cross-entropy, seed 42, best checkpoint on validation loss. Context turns are joined with `</s>` and passed as the first segment; the target utterance is the second.

## Limitations

- DailyDialog is written English dialogue, not spontaneous speech, so performance on spoken or robot interaction may be lower.
- Fear and disgust are rare in the training data and are recognised poorly.
- Results are from a single seed.
- Probabilities for emotion labels are over-confident (mean confidence 76%, 42% correct on the test set), likely because of the class-weighted loss. Polite formulas are often labelled as emotions: "thank you" as joy, "I'm sorry" as sadness. Details: https://github.com/dioarooj/emotion-in-dialogue#calibration
- Emotion recognition should not be used to make decisions about people without their knowledge and consent.
