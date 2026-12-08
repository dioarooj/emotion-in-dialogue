# Emotion in Dialogue: does emotion detection transfer from social media to conversation?

**Live demo:** [huggingface.co/spaces/Aro231/emotion-in-dialogue](https://huggingface.co/spaces/Aro231/emotion-in-dialogue) (a React + TypeScript app that runs the model in your browser, no installation required)

Emotion recognition models are usually trained on social-media text, but social robots and dialogue systems need to recognise emotion **in conversation**, where utterances are short, depend on context and are mostly neutral. This project measures how big that gap is and what closes it.

**Research questions**
1. How well does a model trained on Reddit comments (GoEmotions) recognise emotion in everyday dialogue (DailyDialog)?
2. Does adding the **previous conversational turns** as context improve emotion recognition?
3. How does a small fine-tuned model compare with a **zero-shot LLM**?

> Motivation: in my research on human–robot interaction with the Furhat social robot, the robot needs to react to how a user feels, turn by turn. This repo is a controlled, reproducible version of that problem on open data.

## Results

All models predict 7 classes: Ekman's six basic emotions plus neutral. Because DailyDialog is mostly neutral, I report **macro-F1 over the six emotions only** as the main metric, alongside overall accuracy and macro-F1.

| Model | Trained on | Context turns | Tested on | Accuracy | Macro-F1 | Macro-F1 (emotions only) |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | GoEmotions | 0 | GoEmotions | 0.610 | 0.551 | 0.544 |
| TF-IDF + logistic regression | DailyDialog | 0 | GoEmotions | 0.494 | 0.332 | 0.295 |
| TF-IDF + logistic regression | GoEmotions | 0 | DailyDialog | 0.398 | 0.206 | 0.155 |
| TF-IDF + logistic regression | DailyDialog | 0 | DailyDialog | 0.733 | **0.425** | **0.357** |
| DistilRoBERTa (fine-tuned) | GoEmotions | 0 | GoEmotions | 0.666 | 0.607 | 0.605 |
| DistilRoBERTa (fine-tuned) | DailyDialog | 0 | GoEmotions | 0.513 | 0.397 | 0.369 |
| DistilRoBERTa (fine-tuned) | GoEmotions | 0 | DailyDialog | 0.402 | 0.226 | 0.178 |
| DistilRoBERTa (fine-tuned) | DailyDialog | 0 | DailyDialog | **0.769** | 0.420 | 0.347 |
| DistilRoBERTa (fine-tuned) | DailyDialog | 2 | DailyDialog | **0.778** | 0.422 | 0.348 |
| Qwen2.5-1.5B-Instruct (zero-shot)* | none | 0 | DailyDialog | 0.522 | 0.238 | 0.170 |
| Qwen2.5-1.5B-Instruct (zero-shot)* | none | 2 | DailyDialog | 0.513 | 0.237 | 0.170 |

\* Stratified sample of 1,000 DailyDialog test utterances; all other DailyDialog rows use the full test set (7,740 utterances).

The browser demo uses an 8-bit quantised ONNX export of the context model. Run on the same test set with Transformers.js, it scores 0.787 accuracy, 0.450 macro-F1 and 0.380 emotions-only macro-F1, so quantisation costs nothing here. The small gain over the PyTorch row is probably rounding noise, not a real improvement.

`python -m src.results_table` regenerates this table from `results/*.json`. Confusion matrices are saved in `results/figures/`.

| DistilRoBERTa trained on GoEmotions, tested on DailyDialog | DistilRoBERTa trained on DailyDialog with 2 turns of context |
|---|---|
| ![](results/figures/cm_distilroberta-base_train-goemotions_test-dailydialog.png) | ![](results/figures/cm_distilroberta-base_train-dailydialog_ctx2_test-dailydialog.png) |

## Key findings

- **Emotion detection does not transfer well from social media to conversation.** Trained on Reddit comments, the fine-tuned DistilRoBERTa reaches 0.61 emotions-only macro-F1 in its own domain but only 0.18 on DailyDialog. Training on dialogue itself roughly doubles that, to 0.35.
- **The gap is asymmetric.** Dialogue-trained models transfer to Reddit (0.37 for DistilRoBERTa, 0.30 for TF-IDF) much better than Reddit-trained models transfer to dialogue (0.18 and 0.16).
- **In-domain, the transformer does not beat a TF-IDF baseline on emotions.** On DailyDialog both reach about 0.35 emotions-only macro-F1. The transformer's gains show up in cross-domain transfer and on GoEmotions, which suggests DailyDialog's emotions are largely marked by surface words and the dataset is limited by its heavy class imbalance.
- **Fear and disgust collapse across domains** (TF-IDF F1 0.07 and 0.03 when trained on Reddit), while joy holds up best (0.44).
- **A small zero-shot LLM does not beat even the simplest in-domain baseline.** Qwen2.5-1.5B-Instruct reaches 0.17 emotions-only macro-F1, never correctly identifies fear or disgust, and is not helped by two turns of context.
- **Accuracy is misleading here.** In-domain models reach 73 to 77% accuracy mostly by predicting "no emotion", which is why macro-F1 over the six emotions is the main metric.

- **Conversational context barely changes overall performance.** Adding the previous two turns moves emotions-only macro-F1 from 0.347 to 0.348. It helps anger (0.26 → 0.34) and disgust (0.24 → 0.30) but hurts fear (0.41 → 0.23), the rarest class, where a few test examples swing the score. With a single seed, none of these per-class differences should be read as reliable yet.

## Error analysis

What the confusion matrices (`results/figures/`) show:

- **Most errors are emotions predicted as neutral.** For the dialogue-trained model with context, 38–40% of anger, disgust and sadness utterances are labelled neutral. The model is conservative: it rarely invents an emotion (80% of neutral utterances are correct) but often misses a mild one. This is the expected effect of a test set that is 83% neutral.
- **The Reddit-trained model sees surprise everywhere in conversation.** It labels 39% of neutral DailyDialog utterances as surprise. A likely cause is the label mapping: GoEmotions' *curiosity* and *confusion* are mapped to surprise, and everyday dialogue is full of ordinary questions ("Where are you going?"). Questions look like curiosity to a Reddit model, but annotators of conversation call them neutral. This is a concrete example of how a label taxonomy, not just text style, limits transfer.
- **Disgust does not transfer at all from Reddit** (2% recall). The Reddit model mostly calls it anger (32%) or neutral (28%), so the boundary between the two "rejection" emotions is drawn differently in the two datasets.
- **Anger is confused with surprise** (18% for the dialogue model). Exclamations such as "You did what?!" carry both, and a single label forces a choice.

### Looking at individual errors

I ran the browser model on the full test set and read random samples from the eight most frequent confusions. All examples with context and confidence are in [results/error_review.md](results/error_review.md). Patterns that stand out:

- **Politeness reads as emotion.** The largest single confusion is neutral predicted as joy (671 utterances, 11% of neutral). Most samples are courtesy formulas such as "No problem .", "Thank you very much ." or "That would be great .", which annotators labelled neutral. Utterances with "thank" are predicted joy 89% of the time, but only 58% are gold joy.
- **Apologies read as sadness.** "I'm sorry" is mostly a polite formula in DailyDialog ("Oh , I'm sorry , 447-9626 ."). The model labels 68% of utterances containing "sorry" as sadness; only 20% are gold sadness. This matters for robots, which apologise a lot: in the made-up robot quiz transcript that comes with the timeline app, the robot's "I'm sorry, I didn't understand" was labelled sadness too.
- **Questions and exclamations read as surprise.** "what is it ?" and "Tonight ? I'm afraid I can't ." are predicted surprise; the gold label is neutral.
- **Some gold labels are debatable.** Many gold-joy utterances predicted neutral have no emotional words at all ("I want to go traveling .", "Would you like another beer ?"), and greetings like "Brian ! How have you been ?" are gold joy but predicted surprise. Annotators seem to label by the mood of the whole exchange, which a single label per utterance cannot capture. Part of the measured error is this ambiguity, not model failure.
- **Indirect anger is missed.** "Why don't you watch where you're going ?" is predicted neutral with 94% confidence. Anger without explicit anger words, or expressed through sarcasm, goes unnoticed.

These are my readings of random samples, not a systematic annotation; a proper next step would be to re-label a sample with two annotators and measure agreement.

## Calibration

When the model says it is 80% sure, is it right 80% of the time? This matters because the [Conversation Emotion Timeline](https://github.com/dioarooj/conversation-emotion-timeline) app draws these probabilities as bar heights. `python -m src.calibration` checks this on the browser model's test-set predictions.

![Reliability diagram](results/figures/calibration_onnx-q8_ctx2_test-dailydialog.png)

- **Overall the model looks well calibrated** (expected calibration error, ECE, 0.05), but only because 71% of predictions are neutral and those are, if anything, slightly under-confident: 87% mean confidence, 94% correct.
- **When it predicts an emotion, it is strongly over-confident.** Emotion predictions have 76% mean confidence but are correct only 42% of the time (ECE 0.34). Surprise is the worst: 80% mean confidence, 24% correct. Sadness: 77% confidence, 22% correct.
- **A likely cause is the class-weighted loss used in training.** It boosts rare emotions so they are not ignored, which shifts probability away from neutral: the model's average neutral probability is 0.67, while 82% of test utterances are neutral. Class weights help recall of rare emotions but make the raw probabilities too high for them.

Practical consequence: treat a single high-confidence emotion label as a hint, not a fact. Patterns across many turns, as in the timeline app, are more trustworthy than any one bar.

## Data

| Dataset | Domain | Size used | Labels | Licence |
|---|---|---|---|---|
| [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020) | Reddit comments | 39.5k train / 5k test | 28 fine-grained, mapped to Ekman + neutral with the official mapping | Apache 2.0 |
| [DailyDialog](https://huggingface.co/datasets/li2017dailydialog/daily_dialog) (Li et al., 2017) | Written everyday dialogues | 13k dialogues, ~100k utterances | Ekman + "no emotion" | CC BY-NC-SA 4.0 |

Choices worth knowing:
- GoEmotions comments whose labels map to **more than one** Ekman category are dropped (3,855 of 43,410 training comments) so that every example has one gold label.
- DailyDialog is about 83% "no emotion", and fear and disgust are rare in both datasets. Training uses class-weighted loss for this reason.

## Method

- **Baseline:** TF-IDF on word 1–2-grams + class-balanced logistic regression.
- **Fine-tuned model:** `distilroberta-base`, 3 epochs, lr 3e-5, batch 32, class-weighted cross-entropy, best checkpoint chosen on the validation set. With context, the previous turns are the first segment and the target utterance is the second.
- **Zero-shot LLM:** `Qwen2.5-1.5B-Instruct`, greedy decoding, one-word answer parsed to a label, stratified sample of 1,000 test utterances.
- Fixed seed (42). Every run writes its config and metrics to `results/<run>.json`.

## Reproduce

```bash
git clone https://github.com/dioarooj/emotion-in-dialogue
cd emotion-in-dialogue
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.baseline --train goemotions          # ~1 min on a laptop
./run_all.sh                                       # everything; use a GPU for fine-tuning
```

No GPU? Open a free Google Colab or Kaggle notebook, clone the repo and run `./run_all.sh` there. Fine-tuning takes roughly 20 minutes per run on a T4. On a laptop CPU, add `--max-train 8000` to the fine-tuning commands.

### Demo

**Live demo:** [huggingface.co/spaces/Aro231/emotion-in-dialogue](https://huggingface.co/spaces/Aro231/emotion-in-dialogue) · **Model:** [Aro231/emotion-in-dialogue](https://huggingface.co/Aro231/emotion-in-dialogue)

```bash
python app.py --model models/distilroberta-base_train-dailydialog_ctx2/best
```

Opens a local Gradio app where you type an utterance and, optionally, the previous turn. The online demo is a React + TypeScript app in `web/` that runs the same model in the browser with Transformers.js, in a Web Worker so the page stays responsive. See [web/README.md](web/README.md) to run or rebuild it.

**Used in:** [Conversation Emotion Timeline](https://github.com/dioarooj/conversation-emotion-timeline) ([live demo](https://huggingface.co/spaces/Aro231/conversation-emotion-timeline)), a tool for human–robot interaction studies. Upload a session transcript and it shows each speaker's emotions over the conversation, with a CSV export for analysis.

## Repository layout

```
src/
  labels.py          shared 7-class label set
  data.py            loading and label mapping for both datasets
  baseline.py        Experiment 1: TF-IDF + logistic regression
  finetune.py        Experiment 2: fine-tuned transformer, with or without context
  llm_zero_shot.py   Experiment 3: zero-shot LLM
  metrics.py         macro-F1, confusion matrices, JSON logging
  calibration.py     reliability diagram and calibration error for the browser model
  error_review.py    samples misclassified utterances into results/error_review.md
  results_table.py   builds results/RESULTS.md
app.py               Gradio demo (local)
web/                 React + TypeScript web demo (the live Hugging Face Space)
  scripts/predict-dailydialog.mjs   runs the browser model on the DailyDialog test set
space/               earlier plain HTML/JS version of the demo
MODEL_CARD.md        model card uploaded with the model
src/push_to_hub.py   uploads the trained model to the Hugging Face Hub
  src/export_onnx.py   converts it to ONNX for the browser demo
run_all.sh           runs every experiment
results/             metrics (JSON), figures, error review
  predictions/       every test-set prediction of the browser model, with probabilities
```

## Limitations and ethics

- DailyDialog is **written** dialogue from English-learning websites, not spontaneous speech; results may not hold for spoken interaction with a robot.
- Ekman categories simplify emotion. Annotator agreement on both datasets is moderate, so part of the "error" is label noise.
- Emotion recognition should not be used to make decisions about people without their knowledge or consent.

## Next steps

- Repeat the fine-tuning runs with 3 to 5 seeds and report mean ± standard deviation, so the context effect can be tested properly.
- Fix the over-confidence on emotion predictions: fit temperature scaling or a prior correction on the validation set, and compare against training without class weights.
- Re-label a sample of errors with two annotators to separate model errors from ambiguous gold labels.
- Evaluate on spoken, multimodal data (e.g. MELD) and add prosody.
- Test on German dialogue.
- Run inside a Furhat interaction and measure whether emotion-aware responses change user ratings. A first step is done: [Conversation Emotion Timeline](https://github.com/dioarooj/conversation-emotion-timeline) analyses HRI session transcripts after the fact.

## Author

**Aro**, cognitive scientist working on NLP for human–robot interaction. [GitHub](https://github.com/dioarooj) · [Hugging Face](https://huggingface.co/Aro231)

## Licence

Code: MIT. Datasets keep their original licences (see above).
