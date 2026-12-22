# Emotion in Dialogue: does emotion detection transfer from social media to conversation?

**New research extension:** [Tigramite causal time-series analysis with held-out lagged panel regressions in Python and Stata](causal/README.md) ([recorded discovery results](results/causal/README.md)).

**Live demo:** [huggingface.co/spaces/Aro231/emotion-in-dialogue](https://huggingface.co/spaces/Aro231/emotion-in-dialogue) (a React + TypeScript app that runs the model in your browser, no installation required)

Emotion recognition models are usually trained on social-media text, but social robots and dialogue systems need to recognise emotion **in conversation**, where utterances are short, depend on context and are mostly neutral. This project measures how big that gap is and what closes it.

**Research questions**
1. How well does a model trained on Reddit comments (GoEmotions) recognise emotion in everyday dialogue (DailyDialog)?
2. Does adding the **previous conversational turns** as context improve emotion recognition?
3. How does a small fine-tuned model compare with a **zero-shot LLM**?
4. How far do **small networks written and trained from scratch** in PyTorch get, without any pretraining, and does a hierarchical model of the conversation make context useful?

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

### Models written from scratch in PyTorch

Four small networks (about 2M parameters each) implemented in `src/scratch/` and trained from random initialisation, with no pretrained weights or word embeddings. Every number is the mean ± standard deviation over 3 seeds; all test sets are complete. The whole experiment (7 runs × 3 seeds) took about two hours on a 4-core CPU, no GPU needed.

| Model | Parameters | Trained on | Context turns | Tested on | Accuracy | Macro-F1 | Macro-F1 (emotions only) |
|---|---|---|---|---|---|---|---|
| TextCNN | 1.74M | DailyDialog | 0 | DailyDialog | 0.822 ± 0.006 | 0.470 ± 0.014 | 0.399 ± 0.016 |
| TextCNN | 1.74M | DailyDialog | 0 | GoEmotions | 0.451 ± 0.007 | 0.227 ± 0.005 | 0.176 ± 0.006 |
| BiLSTM + attention | 1.93M | DailyDialog | 0 | DailyDialog | 0.804 ± 0.004 | 0.420 ± 0.027 | 0.343 ± 0.033 |
| BiLSTM + attention | 1.93M | DailyDialog | 0 | GoEmotions | 0.457 ± 0.008 | 0.265 ± 0.021 | 0.219 ± 0.024 |
| Transformer (2 layers) | 1.88M | DailyDialog | 0 | DailyDialog | 0.804 ± 0.006 | 0.427 ± 0.017 | 0.351 ± 0.020 |
| Transformer (2 layers) | 1.88M | DailyDialog | 0 | GoEmotions | 0.453 ± 0.003 | 0.260 ± 0.006 | 0.215 ± 0.007 |
| Hierarchical BiLSTM-GRU | 2.08M | DailyDialog | 2 | DailyDialog | 0.801 ± 0.000 | 0.459 ± 0.003 | 0.388 ± 0.004 |
| Hierarchical BiLSTM-GRU | 2.08M | DailyDialog | 2 | GoEmotions | 0.455 ± 0.003 | 0.270 ± 0.008 | 0.226 ± 0.009 |
| TextCNN | 1.81M | GoEmotions | 0 | DailyDialog | 0.390 ± 0.005 | 0.208 ± 0.007 | 0.161 ± 0.008 |
| TextCNN | 1.81M | GoEmotions | 0 | GoEmotions | 0.649 ± 0.003 | 0.577 ± 0.004 | 0.568 ± 0.005 |
| BiLSTM + attention | 1.99M | GoEmotions | 0 | DailyDialog | 0.350 ± 0.007 | 0.205 ± 0.007 | 0.167 ± 0.007 |
| BiLSTM + attention | 1.99M | GoEmotions | 0 | GoEmotions | 0.657 ± 0.001 | 0.597 ± 0.005 | 0.592 ± 0.006 |
| Transformer (2 layers) | 1.94M | GoEmotions | 0 | DailyDialog | 0.350 ± 0.012 | 0.194 ± 0.008 | 0.153 ± 0.006 |
| Transformer (2 layers) | 1.94M | GoEmotions | 0 | GoEmotions | 0.627 ± 0.006 | 0.556 ± 0.007 | 0.549 ± 0.007 |

`./run_scratch.sh` reproduces this table (`results/scratch/summary.md`). Per-seed scores and training curves are in `results/scratch/*.json`; the first seed's full report and confusion matrix are in `results/` and `results/figures/` like the other runs.

| TextCNN trained and tested on DailyDialog | Hierarchical context model, 2 turns of context |
|---|---|
| ![](results/figures/cm_scratch-cnn_train-dailydialog_test-dailydialog.png) | ![](results/figures/cm_scratch-hier_train-dailydialog_ctx2_test-dailydialog.png) |

## Key findings

- **Emotion detection does not transfer well from social media to conversation.** Trained on Reddit comments, the fine-tuned DistilRoBERTa reaches 0.61 emotions-only macro-F1 in its own domain but only 0.18 on DailyDialog. Training on dialogue itself roughly doubles that, to 0.35.
- **The gap is asymmetric.** Dialogue-trained models transfer to Reddit (0.37 for DistilRoBERTa, 0.30 for TF-IDF) much better than Reddit-trained models transfer to dialogue (0.18 and 0.16).
- **In-domain, the transformer does not beat a TF-IDF baseline on emotions.** On DailyDialog both reach about 0.35 emotions-only macro-F1. The transformer's gains show up in cross-domain transfer and on GoEmotions, which suggests DailyDialog's emotions are largely marked by surface words and the dataset is limited by its heavy class imbalance.
- **Fear and disgust collapse across domains** (TF-IDF F1 0.07 and 0.03 when trained on Reddit), while joy holds up best (0.44).
- **A small zero-shot LLM does not beat even the simplest in-domain baseline.** Qwen2.5-1.5B-Instruct reaches 0.17 emotions-only macro-F1, never correctly identifies fear or disgust, and is not helped by two turns of context.
- **A 1.7M-parameter CNN trained from scratch is the best in-domain model on DailyDialog.** It reaches 0.399 ± 0.016 emotions-only macro-F1, above TF-IDF (0.357) and the fine-tuned DistilRoBERTa (0.347). Together with the TF-IDF result, this supports the view that DailyDialog emotions are carried mainly by local word patterns ("thank you so much", "I'm sorry"), which width-2 to 4 convolutions capture directly. The DistilRoBERTa number is a single seed, so the gap to it should be confirmed with more fine-tuning seeds.
- **Pretraining matters most for transfer, not in-domain.** On GoEmotions the best from-scratch model (BiLSTM + attention, 0.592 ± 0.006) is within 0.013 of DistilRoBERTa (0.605). Trained on Reddit and tested on dialogue, all from-scratch models land at 0.15 to 0.17, the same as TF-IDF and slightly below DistilRoBERTa (0.178). They also inherit the same failure: 65 to 78% recall but under 4% precision on surprise, the label-mapping effect described under Error analysis.
- **Context helps when the model is built for it.** Running the same BiLSTM encoder over the previous two turns and combining them with a GRU raises emotions-only macro-F1 from 0.343 ± 0.033 to 0.388 ± 0.004, a gain larger than the seed spread, and the result varies much less across seeds. Simply putting the previous turns in front of the utterance, as in the DistilRoBERTa context run, changed almost nothing (0.347 → 0.348). In the first seed the gain is largest for anger (0.32 → 0.37) and fear (0.29 → 0.36).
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
- **From-scratch PyTorch models** (`src/scratch/`, no pretrained weights or embeddings): a word-level tokenizer and vocabulary built from the training set, then
  - **TextCNN**: embeddings, convolutions of width 2, 3 and 4, masked max-pooling;
  - **BiLSTM + attention**: a bidirectional LSTM with additive attention pooling that ignores padding;
  - **Transformer**: 2 pre-norm layers with hand-written multi-head self-attention, sinusoidal positions and attention pooling;
  - **Hierarchical context model**: the BiLSTM encoder applied to each of the last 3 turns, a GRU over the turn vectors, and the target utterance's own vector concatenated before the classifier.
  All use AdamW with a one-cycle learning-rate schedule, gradient clipping, square-root inverse-frequency class weights, and the best epoch on validation macro-F1. Each is trained with 3 seeds (0, 1, 2) and reported as mean ± standard deviation.
- Fixed seed (42) for the baseline and fine-tuned runs. Every run writes its config and metrics to `results/<run>.json`.

## Serving the model in production: API, Docker, CI and drift monitoring

The from-scratch TextCNN is also packaged as a small production service in [`serve/`](serve/): exported to ONNX (7 MB, no PyTorch at inference time), served by FastAPI with input validation, Prometheus metrics and a drift monitor, shipped as a Docker image and checked by GitHub Actions on every change (unit tests, image build, container smoke test).

```bash
pip install -r serve/requirements.txt
uvicorn serve.app:app --port 8000                     # or: docker build -t emotion-api . && docker run -p 8000:8000 emotion-api
curl -s localhost:8000/v1/predict -H 'content-type: application/json' -d '{"text": "I really miss my grandmother, I feel so sad."}'
# {"label": "sadness", "confidence": ..., "probabilities": {...}}
```

| endpoint | what it does |
|---|---|
| `POST /v1/predict`, `POST /v1/predict/batch` | label and probabilities for one utterance, or up to 256 |
| `GET /v1/monitor` | drift monitor: label-distribution PSI, mean confidence, share of unknown words, alert and reasons |
| `GET /metrics` | Prometheus: request counts, inference latency, confidence histogram, drift gauges |
| `GET /health`, `GET /ready` | liveness, and readiness with the model's version and test scores |

The served model scores 0.418 emotions-only macro-F1 on the DailyDialog test set (single seed; the 3-seed mean above is 0.399 ± 0.016), and the ONNX graph matches PyTorch to within 6e-6. The service stores no text, only predicted labels, confidences and unknown-word shares for monitoring.

**Can the service tell when it stops working?** Without gold labels, a deployed model cannot measure its own accuracy. [`serve/drift_experiment.py`](serve/drift_experiment.py) replays labelled test data through the exported model and the service's own monitor (20 random orders per scenario) to check which warning signals actually track a real loss of accuracy:

![Drift monitor on replayed traffic](results/figures/serving_drift.png)

| scenario (monitor window 250 requests) | label PSI > 0.2 | confidence drop > 0.08 | unknown words +3 points | any signal |
|---|---|---|---|---|
| in-domain DailyDialog traffic: false alarms | 0% of checks | 0% | 0% | **0%** |
| switch to Reddit comments (GoEmotions) after 2,000 requests: caught | 2/20 | 20/20 after 1,125 requests | **20/20 after 100 requests** | 20/20 after 100 |
| Reddit share rising gradually from 0 to 100%: share at first alert | never | 85% (10/20 runs) | **30%** | 30% |
| same domain, emotional turns over-sampled to 50% (label shift): checks flagged | **51%** | 0% | 0% | 51% |

- **The shift that hurts most is nearly invisible in the model's outputs.** On Reddit comments the true emotions-only macro-F1 falls from 0.35 to 0.18 (gold labels, 500-request windows), yet the predicted-label distribution barely moves (PSI 0.065 over the whole GoEmotions test set) and mean confidence only drops from 0.84 to 0.79. Monitoring outputs alone would have missed it.
- **A cheap input signal catches it.** Unknown words rise from 0.9% to 10.3% of tokens, and the vocabulary check fires within 100 requests with no false alarms on in-domain traffic.
- **Each signal covers a different failure.** When the same kind of conversation simply becomes more emotional, only the label-distribution check reacts. So the service alerts on any of the three. Smaller windows react faster; at 100 requests the label check starts to raise occasional false alarms (0.3% of checks). Full tables for windows of 100 to 1,000 are in [`results/serving/drift.json`](results/serving/drift.json).

**Latency** ([`serve/loadtest.py`](serve/loadtest.py), measured in a 4-vCPU cloud container without GPU, one uvicorn worker, load generator on the same machine): 2.4 ms median and 3.2 ms p95 per request at one request in flight (398 requests/s); 9.8 ms median at 8 in flight (777 requests/s); batches of 32 reach about 7,500 utterances/s. Running several uvicorn workers in one container added about 40 ms per request in this setup, so the image runs one worker and scales by adding containers.

## Reproduce

```bash
git clone https://github.com/dioarooj/emotion-in-dialogue
cd emotion-in-dialogue
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.baseline --train goemotions          # ~1 min on a laptop
./run_all.sh                                       # everything; use a GPU for fine-tuning
./run_scratch.sh                                   # from-scratch PyTorch models, 3 seeds each, CPU is fine
python -m pytest tests/                            # unit tests for the from-scratch models and data loading

python -m serve.export                             # train the TextCNN and export it to serve/model/ (CPU, ~2 min)
python -m serve.drift_experiment                   # drift-monitor experiment above
python -m pytest tests/test_serve.py               # API, tokenizer and monitor tests (also run in CI)
```

If the Hugging Face Hub is not reachable, download the original DailyDialog release (`dialogues_{split}.txt` and `dialogues_emotion_{split}.txt` for train, validation and test) and point `DAILYDIALOG_DIR` at that folder. The loader then reads those files instead, with the same dialogues and labels.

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
  scratch/           Experiment 4: models written and trained from scratch in PyTorch
    vocab.py         tokenizer and vocabulary
    layers.py        attention pooling, multi-head self-attention, Transformer block
    models.py        TextCNN, BiLSTM + attention, Transformer, hierarchical context model
    train.py         training loop, multi-seed evaluation
    summary.py       builds results/scratch/summary.md (mean ± std)
serve/               production service for the from-scratch TextCNN
  export.py          trains and exports to ONNX with vocabulary and reference statistics
  app.py             FastAPI app: prediction, batch, monitor, Prometheus metrics
  monitor.py         sliding-window drift monitor (label PSI, confidence, unknown words)
  textproc.py        tokenizer without PyTorch (tested against the training tokenizer)
  drift_experiment.py  replays labelled traffic to test the monitor
  loadtest.py        latency and throughput
  model/             the exported model, vocabulary and metadata
Dockerfile           API image (python:3.12-slim + onnxruntime, non-root, health check)
.github/workflows/   CI: serving tests, image build and container smoke test
tests/               unit tests (shapes, padding masks, overfitting a tiny batch, data loading)
app.py               Gradio demo (local)
web/                 React + TypeScript web demo (the live Hugging Face Space)
  scripts/predict-dailydialog.mjs   runs the browser model on the DailyDialog test set
space/               earlier plain HTML/JS version of the demo
MODEL_CARD.md        model card uploaded with the model
src/push_to_hub.py   uploads the trained model to the Hugging Face Hub
  src/export_onnx.py   converts it to ONNX for the browser demo
run_all.sh           runs every experiment
run_scratch.sh       runs the from-scratch experiment
results/             metrics (JSON), figures, error review
  predictions/       every test-set prediction of the browser model, with probabilities
```

## Limitations and ethics

- DailyDialog is **written** dialogue from English-learning websites, not spontaneous speech; results may not hold for spoken interaction with a robot.
- Ekman categories simplify emotion. Annotator agreement on both datasets is moderate, so part of the "error" is label noise.
- Emotion recognition should not be used to make decisions about people without their knowledge or consent.

## Next steps

- Repeat the fine-tuning runs with 3 to 5 seeds and report mean ± standard deviation, as the from-scratch runs already do, so the context effect and the CNN-versus-DistilRoBERTa gap can be tested properly.
- Give the fine-tuned transformer the same hierarchical treatment of context (encode each turn separately, then model the sequence of turns), since that is what made context useful for the from-scratch models.
- Fix the over-confidence on emotion predictions: fit temperature scaling or a prior correction on the validation set, and compare against training without class weights.
- Re-label a sample of errors with two annotators to separate model errors from ambiguous gold labels.
- Evaluate on spoken, multimodal data (e.g. MELD) and add prosody.
- Test on German dialogue.
- Run inside a Furhat interaction and measure whether emotion-aware responses change user ratings. A first step is done: [Conversation Emotion Timeline](https://github.com/dioarooj/conversation-emotion-timeline) analyses HRI session transcripts after the fact.

## Author

**Aro**, cognitive scientist working on NLP for human–robot interaction. [GitHub](https://github.com/dioarooj) · [Hugging Face](https://huggingface.co/Aro231)

## Licence

Code: MIT. Datasets keep their original licences (see above).
