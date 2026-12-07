| Model                      | Trained on       |   Context turns | Tested on   |    n |   Accuracy |   Macro-F1 |   Macro-F1 (emotions only) |
|:---------------------------|:-----------------|----------------:|:------------|-----:|-----------:|-----------:|---------------------------:|
| tfidf+logreg               | dailydialog      |               0 | dailydialog | 7740 |      0.733 |      0.425 |                      0.357 |
| distilroberta-base         | dailydialog      |               2 | dailydialog | 7740 |      0.778 |      0.422 |                      0.348 |
| distilroberta-base         | dailydialog      |               0 | dailydialog | 7740 |      0.769 |      0.42  |                      0.347 |
| Qwen/Qwen2.5-1.5B-Instruct | none (zero-shot) |               0 | dailydialog | 1000 |      0.522 |      0.238 |                      0.17  |
| Qwen/Qwen2.5-1.5B-Instruct | none (zero-shot) |               2 | dailydialog | 1000 |      0.513 |      0.237 |                      0.17  |
| distilroberta-base         | goemotions       |               0 | dailydialog | 7740 |      0.402 |      0.226 |                      0.178 |
| tfidf+logreg               | goemotions       |               0 | dailydialog | 7740 |      0.398 |      0.206 |                      0.155 |
| distilroberta-base         | goemotions       |               0 | goemotions  | 4968 |      0.666 |      0.607 |                      0.605 |
| tfidf+logreg               | goemotions       |               0 | goemotions  | 4968 |      0.61  |      0.551 |                      0.544 |
| distilroberta-base         | dailydialog      |               0 | goemotions  | 4968 |      0.513 |      0.397 |                      0.369 |
| distilroberta-base         | dailydialog      |               2 | goemotions  | 4968 |      0.507 |      0.365 |                      0.33  |
| tfidf+logreg               | dailydialog      |               0 | goemotions  | 4968 |      0.494 |      0.332 |                      0.295 |
