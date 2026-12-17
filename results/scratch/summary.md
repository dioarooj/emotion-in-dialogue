Mean ± standard deviation over 3 seeds.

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
