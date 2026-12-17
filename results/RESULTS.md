| Model                      | Trained on       |   Context turns | Tested on   |    n |   Accuracy |   Macro-F1 |   Macro-F1 (emotions only) |
|:---------------------------|:-----------------|----------------:|:------------|-----:|-----------:|-----------:|---------------------------:|
|                            |                  |               0 |             | 7740 |      0.787 |      0.45  |                      0.38  |
| scratch-cnn                | dailydialog      |               0 | dailydialog | 7740 |      0.826 |      0.486 |                      0.418 |
| scratch-hier               | dailydialog      |               2 | dailydialog | 7740 |      0.8   |      0.459 |                      0.389 |
| scratch-bilstm             | dailydialog      |               0 | dailydialog | 7740 |      0.799 |      0.439 |                      0.365 |
| tfidf+logreg               | dailydialog      |               0 | dailydialog | 7740 |      0.733 |      0.425 |                      0.357 |
| distilroberta-base         | dailydialog      |               2 | dailydialog | 7740 |      0.778 |      0.422 |                      0.348 |
| distilroberta-base         | dailydialog      |               0 | dailydialog | 7740 |      0.769 |      0.42  |                      0.347 |
| scratch-transformer        | dailydialog      |               0 | dailydialog | 7740 |      0.812 |      0.404 |                      0.323 |
| Qwen/Qwen2.5-1.5B-Instruct | none (zero-shot) |               0 | dailydialog | 1000 |      0.522 |      0.238 |                      0.17  |
| Qwen/Qwen2.5-1.5B-Instruct | none (zero-shot) |               2 | dailydialog | 1000 |      0.513 |      0.237 |                      0.17  |
| distilroberta-base         | goemotions       |               0 | dailydialog | 7740 |      0.402 |      0.226 |                      0.178 |
| tfidf+logreg               | goemotions       |               0 | dailydialog | 7740 |      0.398 |      0.206 |                      0.155 |
| scratch-bilstm             | goemotions       |               0 | dailydialog | 7740 |      0.341 |      0.199 |                      0.161 |
| scratch-cnn                | goemotions       |               0 | dailydialog | 7740 |      0.384 |      0.199 |                      0.151 |
| scratch-transformer        | goemotions       |               0 | dailydialog | 7740 |      0.336 |      0.183 |                      0.144 |
| distilroberta-base         | goemotions       |               0 | goemotions  | 4968 |      0.666 |      0.607 |                      0.605 |
| scratch-bilstm             | goemotions       |               0 | goemotions  | 4968 |      0.658 |      0.604 |                      0.601 |
| scratch-cnn                | goemotions       |               0 | goemotions  | 4968 |      0.652 |      0.582 |                      0.574 |
| scratch-transformer        | goemotions       |               0 | goemotions  | 4968 |      0.635 |      0.566 |                      0.559 |
| tfidf+logreg               | goemotions       |               0 | goemotions  | 4968 |      0.61  |      0.551 |                      0.544 |
| distilroberta-base         | dailydialog      |               0 | goemotions  | 4968 |      0.513 |      0.397 |                      0.369 |
| distilroberta-base         | dailydialog      |               2 | goemotions  | 4968 |      0.507 |      0.365 |                      0.33  |
| tfidf+logreg               | dailydialog      |               0 | goemotions  | 4968 |      0.494 |      0.332 |                      0.295 |
| scratch-bilstm             | dailydialog      |               0 | goemotions  | 4968 |      0.463 |      0.288 |                      0.246 |
| scratch-hier               | dailydialog      |               2 | goemotions  | 4968 |      0.459 |      0.279 |                      0.236 |
| scratch-transformer        | dailydialog      |               0 | goemotions  | 4968 |      0.457 |      0.254 |                      0.207 |
| scratch-cnn                | dailydialog      |               0 | goemotions  | 4968 |      0.452 |      0.234 |                      0.184 |
