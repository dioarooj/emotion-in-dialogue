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

### Adapting a pretrained model with LoRA (written from scratch)

How do you adapt an emotion model to a new kind of text when you only have a few hundred labelled examples? [`src/scratch/lora.py`](src/scratch/lora.py) implements LoRA (Hu et al., 2021) directly in PyTorch, without a library: each linear layer of the Transformer keeps its pretrained weight frozen and learns a low-rank update scaled by alpha / r, with the second matrix starting at zero so training starts exactly from the pretrained model. The update can be merged into the weight after training (no extra cost at inference) or switched off.

Setup, all on a 4-core CPU without GPU: the 2-layer Transformer from above is pretrained on GoEmotions (Reddit) with a vocabulary fixed at pretraining time, like a released model (3.1% of DailyDialog test tokens are then unknown). It is adapted to DailyDialog with 250, 1,000 or 4,000 labelled turns, sampled as whole conversations, choosing the epoch on 2,000 validation turns and testing on all 7,740 test turns. Mean ± standard deviation over 3 seeds (different samples and initialisations); the pretrained model is the same for all.

| method | trained parameters | 250 turns | 1,000 turns | 4,000 turns | GoEmotions after (4,000) |
|---|---:|---:|---:|---:|---:|
| pretrained on Reddit, no adaptation | 0 | 0.158 | 0.158 | 0.158 | 0.539 |
| same Transformer trained from scratch | 1,940,231 | 0.075 ± 0.012 | 0.126 ± 0.012 | 0.179 ± 0.016 | 0.136 |
| classifier only | 903 | 0.184 ± 0.010 | 0.186 ± 0.007 | 0.201 ± 0.004 | 0.405 |
| **LoRA, rank 8, all linear layers + classifier** | **25,479 (1.3%)** | 0.179 ± 0.029 | 0.198 ± 0.004 | **0.235 ± 0.007** | 0.365 |
| full fine-tuning | 1,940,231 | 0.192 ± 0.022 | 0.205 ± 0.016 | 0.237 ± 0.010 | 0.412 |

Emotions-only macro-F1 on DailyDialog test; full results in [`results/scratch/lora.json`](results/scratch/lora.json).

![LoRA against full fine-tuning and training from scratch](results/figures/lora.png)

- **Pretraining is what makes small data usable.** Trained from scratch, the same network reaches only 0.075 with 250 turns and 0.179 with 4,000; every pretrained variant is better at every size.
- **LoRA matches full fine-tuning while training 1.3% of the weights.** With 4,000 turns, LoRA reaches 0.235 against 0.237 for full fine-tuning and 0.201 for training only the classifier. With 250 turns there is too little data for the extra flexibility: the classifier alone is as good, and LoRA varies most between seeds.
- **What has to be stored per task is tiny.** The adapter is 25,479 numbers (about 100 KB) against 1.94 million (7.8 MB) for a fully fine-tuned copy. Merging it into the weights changes the outputs by at most 5e-6.
- **LoRA did not protect what was pretrained here.** On GoEmotions it ends lower than full fine-tuning (0.365 vs 0.412 at 4,000 turns). Two things contribute: LoRA used the higher learning rate that suited it (2e-3 against 5e-4 for full fine-tuning), and the classifier is shared between both tasks. Switching the adapters off recovers 0.48 to 0.51 but not the original 0.539, because the classifier was retrained; keeping a separate classifier per task would restore it exactly.
- These are small-data numbers (at most 5% of the training set). With all 87,170 turns, the from-scratch TextCNN above reaches 0.399.

```bash
DAILYDIALOG_DIR=path/to/dailydialog python -m src.scratch.lora   # about 25 minutes on a 4-core CPU
python -m pytest tests/test_lora.py
```

The tests check that LoRA starts exactly at the pretrained model, that only the adapters and the classifier are trainable (with the exact parameter count), that training leaves the frozen weights untouched, and that merging gives the same outputs and can be undone.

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

### Deploying to a cluster or the cloud

The same image is ready for three targets, none of which needs a cloud account to test:

| target | files | how it is checked |
|---|---|---|
| Kubernetes | [`deploy/k8s/base`](deploy/k8s/base): Deployment (2 replicas, readiness and liveness probes on `/ready` and `/health`, CPU and memory limits, non-root user, read-only file system), Service, HorizontalPodAutoscaler (2 to 10 pods at 70% CPU), PodDisruptionBudget, all assembled with Kustomize | every change: CI starts a local cluster with [kind](https://kind.sigs.k8s.io/), loads the freshly built image, applies the manifests, waits for the rollout, sends a prediction through the Service and checks the label, then does a rolling restart and checks both replicas are ready again |
| GitHub container registry | [`.github/workflows/release.yml`](.github/workflows/release.yml) | pushing a version tag (e.g. `v1.0.0`) publishes `ghcr.io/dioarooj/emotion-in-dialogue-api` |
| Google Cloud Run | [`deploy/cloudrun/service.yaml`](deploy/cloudrun/service.yaml) (scales to zero, 8 requests per instance) and [`.github/workflows/deploy-cloud-run.yml`](.github/workflows/deploy-cloud-run.yml) | runs only by hand, once a project and keyless Workload Identity sign-in are set in the repository settings; it builds, pushes to Artifact Registry, deploys and smoke-tests `/ready` |

The image runs one uvicorn worker, so scaling is done by adding pods (see the latency notes above). With the image published:

```bash
kubectl apply -k deploy/k8s/base
kubectl port-forward svc/emotion-api 8080:80
curl -s localhost:8080/v1/predict -H 'content-type: application/json' -d '{"text": "That is wonderful news!"}'
```

### A/B testing a change to the listener

Should a social robot react to emotions more often? A simple change is to answer "neutral" only when the model is at least t sure, instead of taking its most likely label. The service can run that as an A/B test ([`serve/ab.py`](serve/ab.py)): with `AB_EXPERIMENT` set, a request with a `user_id` is assigned to A or B by a hash of the user, so a user always gets the same variant; `POST /v1/feedback` records whether the reply was right and `GET /v1/experiment` reports the rates, a sample-ratio check of the traffic split, a z-test and a sequential test.

Because DailyDialog has gold labels, replayed traffic shows the true effect, so [`serve/ab_experiment.py`](serve/ab_experiment.py) can check how often each way of reading an A/B test gets it right. On the 7,740 test turns, B with t = 0.6 recognises more emotional turns (61% against 54%) but gives 3 points fewer correct replies overall (79.9% against 82.9%); with t = 0.5 the drop is 0.7 points. Each simulated experiment draws conversations (one conversation = one user, 7.7 turns on average) with replacement, assigns them with the service's hash, and is checked every 25 conversations; 2,000 experiments per scenario, 1,250 conversations each, the size planned for 80% power against the 3-point drop.

![False alarms and power of four ways to read an A/B test](results/figures/serving_ab.png)

| reading of the test | false alarms, A against A | detects B (t = 0.6), 3 points worse | detects B (t = 0.5), 0.7 points worse |
|---|---:|---:|---:|
| requests treated as independent, read once at the planned size | **15.3%** | 91% | 25% |
| variance by conversation (delta method), read once | 4.6% | 79% | 11% |
| variance by conversation, stop the first time p < 0.05 | **33.6%** | 90% | 42% |
| sequential test (mSPRT), stop when it rejects | 1.1% | 46% | 2% |
| sequential test, allowed three times as long | 2.3% | 98% (median stop at 1,375 conversations) | |

- **Treating requests as independent triples the false alarms.** Turns of the same conversation are alike, so the real variance is 1.86 times the textbook one (the design effect, measured on the replay). Ignoring it makes A look different from itself in 15% of experiments instead of 5%, and the sample-size plan comes out at 331 conversations per arm instead of the 617 that are needed.
- **Checking a z-test as data comes in and stopping at the first p < 0.05 is worse still.** A against itself is declared different in 34% of experiments.
- **The sequential test is safe to watch continuously, and pays with time.** mSPRT (Johari et al., 2017) keeps false alarms at 1 to 2% however often it is checked. At the fixed-test horizon it catches the 3-point drop in only 46% of experiments; allowed three times as long, it catches it in 98%, usually after about the same number of conversations as the fixed test.
- **A 0.7-point drop is out of reach at this size.** Detecting it with 80% power would take about 10,600 conversations per arm.

```bash
DAILYDIALOG_DIR=path/to/dailydialog python -m serve.ab_experiment   # under a minute on a CPU
AB_EXPERIMENT=neutral-threshold AB_NEUTRAL_THRESHOLD=0.6 uvicorn serve.app:app
python -m pytest tests/test_ab.py
```

## Workflow automation: routing messages by emotion with n8n

The API above answers one question per message. In a support inbox or a study chat the next step is a
decision: who looks at this message, and how soon? [`automation/`](automation/) does that as an
[n8n](https://n8n.io) workflow that calls the API:

```
Webhook (POST id, text) ─▶ Emotion API /v1/predict ─▶ Routing rules (Code node) ─▶ Switch ─┬─▶ escalate → human-now, 15 min
                                                                                          ├─▶ review   → human-review, 4 h
                                                                                          ├─▶ positive → testimonials
                                                                                          └─▶ standard → auto-reply
```

- **Rules:** a message is escalated when its top emotion is anger, disgust, fear or sadness with
  confidence ≥ 0.5. It goes to review when the four negative emotions together reach 0.25. Joy ≥ 0.5 goes
  to the positive queue, and everything else to the standard queue.
- **Rules in one file:** the rules live in [`triage_rules.js`](automation/triage_rules.js), and
  [`build_workflow.js`](automation/build_workflow.js) copies them into the workflow's Code node. So the
  importable [`emotion_triage.workflow.json`](automation/emotion_triage.workflow.json) and the tests use
  the same code, and CI fails if the committed workflow is out of date.
- **Tested in a real n8n server:** CI starts the API container and the official n8n image, imports and
  publishes the workflow, and posts messages to the webhook ([`automation.yml`](.github/workflows/automation.yml)).

**Replay of all 7,740 DailyDialog test turns through n8n** ([`replay.json`](results/automation/replay.json),
CPU, one request at a time, API and n8n on the same machine):

| | result |
|---|---|
| n8n returns the same label and confidence as the API | 7,740 / 7,740 |
| n8n routes like the rules run outside n8n | 7,740 / 7,740 |
| latency, API alone (p50 / p95) | 3.3 / 4.2 ms |
| latency through n8n (p50 / p95) | 32.4 / 42.0 ms |
| messages sent to a person (escalate + review) | 424 (5.5% of traffic) |
| negative turns that reach a person | 135 of 284 (47.5%) |
| precision of the escalate queue | 0.44 |

- **The workflow is reliable, but the model limits it.** n8n adds about 29 ms per message and changes
  nothing. Only 47.5% of the turns people labelled as anger, disgust, fear or sadness reach a person, and
  more than half of the messages people see are not negative.
- **The review route is cheap.** Without it, 34.5% of negative turns reach a person, with 2.9% of
  traffic. The default review threshold (0.25) raises that to 47.5% for 5.5% of traffic. Lowering it to
  0.1 gets 63% for 10.7% of traffic ([`sweep.json`](results/automation/sweep.json), 35 threshold pairs).
  No setting in the grid gets 70% of negative turns to a person, so a fully automatic inbox would still
  miss many upset customers.

```bash
uvicorn serve.app:app --port 8000                      # the emotion API
node automation/build_workflow.js                      # rebuild the workflow after changing the rules
n8n import:workflow --input=automation/emotion_triage.workflow.json
n8n publish:workflow --id=emotionTriage01 && N8N_BLOCK_ENV_ACCESS_IN_NODE=false n8n start
DAILYDIALOG_DIR=path/to/dailydialog python -m automation.replay --n 0   # all test turns, about 5 minutes
DAILYDIALOG_DIR=path/to/dailydialog python -m automation.sweep          # threshold grid, no n8n needed
node --test automation/*.test.js && python -m pytest tests/test_automation.py
```

## Time series: early-warning signals and mood forecasting in a real mood diary

The models above read emotion from text. This part asks a time-series question about emotion over months: can a person's own mood ratings warn that a depressive shift is coming, and how well can tomorrow's mood be forecast? Data: the published experience-sampling diary of one person who was tapering an antidepressant (Kossakowski et al., 2017, doi:10.5334/jopd.29; the dataset behind Wichers et al., 2016, "Critical slowing down as a personalized early warning signal for depression"). 1,476 prompts over 238 days, up to ten a day. Negative affect is the mean of seven z-scored items (down, lonely, anxious, guilty, doubt, irritated, suspicious); positive affect uses five. Code: [`src/early_warning.py`](src/early_warning.py); results: [`results/early_warning/`](results/early_warning/).

![Daily negative affect, rolling inertia and variance before the detected shift, and next-day forecasts](results/figures/early_warning.png)

**1. Where does mood shift?** A least-squares change point on daily negative affect puts the shift at study day 128 (19 December 2012): afterwards negative affect is 0.34 SD higher. A block-permutation test (weeks shuffled, 2,000 permutations) gives p = 0.004.

**2. Did critical slowing down warn about it?** Theory says that before a tipping point a system recovers more slowly from small perturbations, so moment-to-moment autocorrelation ("emotional inertia") and variance should rise. I computed both in rolling windows over the 128 days before the shift, after Gaussian detrending, using only consecutive prompts on the same day as lag pairs. A Kendall tau alone says little, because rolling windows overlap and trends appear by chance, so each tau is compared with 500 trend-free surrogate series that keep the period's autocorrelation and variance.

| signal (window 64 days, bandwidth 10 days) | Kendall tau | surrogate p |
|---|---:|---:|
| negative affect: inertia (lag-1 autocorrelation) | -0.32 | 0.66 |
| negative affect: variance | 0.19 | 0.38 |
| positive affect: inertia | **0.71** | 0.07 |
| positive affect: variance | -0.16 | 0.58 |

Across 9 combinations of window (25, 50, 75% of the period) and detrending bandwidth (5, 10, 20 days), inertia of negative affect rises in 6 and variance in 8, but none of the 18 trends beats its surrogates at p < .05 ([`sensitivity.csv`](results/early_warning/sensitivity.csv)).

- **Rising indicators are easy to find and hard to trust.** With a 96-day window, inertia and variance of negative affect both rise (tau 0.53 and 0.67), which looks like a clear warning. But surrogate series with no trend at all reach a tau that high in about one run in five for inertia and one in twelve for variance. Without the surrogate test this analysis would have reported early-warning signals.
- **The direction depends on the window.** Negative-affect inertia falls with a 64-day window and rises with a 96-day one. A warning signal that flips with a setting cannot be used for a single person in practice.
- **Positive affect is the closest to a warning.** Inertia of positive affect rose steadily before the shift (tau 0.71), but p = 0.07 is not significant, and it is one of several tests run here.
- This is a simpler pipeline than the original study's (one composite score per valence, daily windows), so it does not overturn their result. It shows how fragile the signal is to analysis choices.

**3. Forecasting tomorrow's mood.** Rolling-origin evaluation: for each of 178 days from day 60 onwards, every model is refit on earlier days only and forecasts that day's mean negative affect. Mean absolute error, in SD units:

| model | MAE | AUC for a high-negative-affect day |
|---|---:|---:|
| yesterday's value (persistence) | 0.420 | **0.72** |
| mean of the last 7 days | 0.396 | 0.57 |
| running mean of all past days | 0.372 | |
| ridge on 7 lags + 7- and 28-day means | 0.354 | 0.62 |
| **AR(1) around the running mean** | **0.350** | 0.67 |

- **Mood is mostly noise around a slow level.** AR(1) beats persistence by 0.07 SD (95% moving-block bootstrap CI 0.02 to 0.12), and the richer ridge model adds nothing over it. Against the plain running mean the gain is small (CI -0.002 to 0.045).
- **Different goals, different winners.** For flagging the days in the person's own top 20% of negative affect (threshold from past days only), simply carrying yesterday forward ranks days best (AUC 0.72), even though its average error is the largest.

```bash
pip install -r requirements-causal.txt
python -m src.early_warning                 # ~25 s on CPU; downloads the pinned data file
python -m pytest tests/test_early_warning.py  # synthetic series with known answers
```

The tests check that the code finds a planted change point, flags inertia that truly rises and does not flag constant inertia, that surrogates keep the autocorrelation and variance, that lag pairs never cross a night or a missed prompt, and that no forecast can see the future.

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
  esm_validation.py  loads the published mood diary (pinned file, SHA-256 checked)
  early_warning.py   change point, early-warning signals with surrogates, rolling-origin forecasts
  error_review.py    samples misclassified utterances into results/error_review.md
  results_table.py   builds results/RESULTS.md
  scratch/           Experiment 4: models written and trained from scratch in PyTorch
    vocab.py         tokenizer and vocabulary
    layers.py        attention pooling, multi-head self-attention, Transformer block
    models.py        TextCNN, BiLSTM + attention, Transformer, hierarchical context model
    train.py         training loop, multi-seed evaluation
    lora.py          LoRA from scratch: low-rank adapters, merging, pretrain-then-adapt experiment
    summary.py       builds results/scratch/summary.md (mean ± std)
serve/               production service for the from-scratch TextCNN
  export.py          trains and exports to ONNX with vocabulary and reference statistics
  app.py             FastAPI app: prediction, batch, monitor, Prometheus metrics
  monitor.py         sliding-window drift monitor (label PSI, confidence, unknown words)
  ab.py              A/B testing: sticky assignment, clustered z-test, mSPRT, sample-ratio check, sample size
  ab_experiment.py   simulated A/B tests on replayed labelled traffic
  textproc.py        tokenizer without PyTorch (tested against the training tokenizer)
  drift_experiment.py  replays labelled traffic to test the monitor
  loadtest.py        latency and throughput
  model/             the exported model, vocabulary and metadata
automation/          n8n workflow that routes messages by emotion
  triage_rules.js    routing rules (also run in the workflow's Code node)
  build_workflow.js  writes emotion_triage.workflow.json from the rules
  replay.py          replays DailyDialog test turns through n8n and scores the routing
  sweep.py           threshold grid: missed negative messages versus work for people
Dockerfile           API image (python:3.12-slim + onnxruntime, non-root, health check)
deploy/k8s/base/     Kubernetes manifests (Deployment, Service, autoscaler, disruption budget) via Kustomize
deploy/k8s/ci/       overlay used by CI on a local kind cluster
deploy/cloudrun/     Google Cloud Run service definition
.github/workflows/   CI: serving tests, image build, container and Kubernetes smoke tests; image release; Cloud Run deploy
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
