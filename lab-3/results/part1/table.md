| configuration | GSM8K acc (95% CI) | vs parent: diff [95% CI], McNemar p | HumanEval pass@1 | answer tokens / pass | mean answer length | cut at 512 or empty | published (Table 1) |
|---|---|---|---|---|---|---|---|
| parent | 72.0 (66.7-76.8) | - | 60.4 | 1.00 | 306 | 3.3% | GSM8K 57.0, HumanEval 42.1 |
| threshold_1.0 | 65.0 (59.4-70.2) | -7.0 [-12.3, -1.7], p=0.017 | 41.5 | 0.99 | 293 | 3.0% | GSM8K 62.0, HumanEval 43.9 |
| threshold_0.9 | 63.7 (58.1-68.9) | -8.3 [-13.7, -3.0], p=0.004 | 40.2 | 2.75 | 291 | 2.7% |  |
| threshold_0.8 | 62.3 (56.7-67.6) | -9.7 [-15.0, -4.3], p=0.001 | - | 3.18 | 290 | 2.3% |  |
| threshold_0.7 | 60.7 (55.0-66.0) | -11.3 [-17.0, -5.7], p=0.000 | - | 3.50 | 288 | 2.0% |  |
| threshold_0.5 | 50.3 (44.7-56.0) | -21.7 [-27.3, -15.7], p=0.000 | - | 4.13 | 293 | 3.7% |  |
| low_confidence_k2 | 60.7 (55.0-66.0) | -11.3 [-17.0, -5.7], p=0.000 | - | 1.85 | 290 | 1.3% |  |
| low_confidence_k4 | 48.7 (43.1-54.3) | -23.3 [-29.3, -17.3], p=0.000 | - | 3.46 | 293 | 6.0% |  |
| margin_k2 | 60.3 (54.7-65.7) | -11.7 [-17.3, -6.0], p=0.000 | - | 1.85 | 288 | 2.7% |  |
| margin_k4 | 48.3 (42.7-54.0) | -23.7 [-30.0, -17.7], p=0.000 | - | 3.46 | 299 | 7.3% |  |
| random_k1 | 54.3 (48.7-59.9) | -17.7 [-23.7, -11.7], p=0.000 | - | 0.99 | 296 | 3.0% |  |
| random_k2 | 49.3 (43.7-55.0) | -22.7 [-28.7, -16.7], p=0.000 | - | 1.85 | 294 | 4.3% |  |
| random_k4 | 36.0 (30.8-41.6) | -36.0 [-42.3, -29.7], p=0.000 | - | 3.45 | 303 | 12.7% |  |

Paired comparisons (difference = second - first, GSM8K unless stated):

| pair | diff [95% bootstrap CI] | first only / second only | McNemar p |
|---|---|---|---|
| threshold_1.0 vs threshold_0.9 | -1.3 [-4.0, 1.3] | 10 / 6 | 0.454 |
| threshold_1.0 vs threshold_0.8 | -2.7 [-6.0, 0.7] | 18 / 10 | 0.185 |
| threshold_1.0 vs threshold_0.7 | -4.3 [-8.3, -0.3] | 27 / 14 | 0.060 |
| threshold_1.0 vs threshold_0.5 | -14.7 [-20.3, -9.0] | 63 / 19 | 0.000 |
| low_confidence_k2 vs random_k2 | -11.3 [-17.0, -5.7] | 56 / 22 | 0.000 |
| low_confidence_k4 vs random_k4 | -12.7 [-18.7, -6.3] | 66 / 28 | 0.000 |
| threshold_1.0 vs random_k1 | -10.7 [-16.0, -5.7] | 49 / 17 | 0.000 |
| low_confidence_k2 vs margin_k2 | -0.3 [-4.7, 4.0] | 23 / 22 | 1.000 |
| low_confidence_k4 vs margin_k4 | -0.3 [-6.0, 5.0] | 37 / 36 | 1.000 |
| humaneval parent vs threshold_1.0 | -18.9 [-26.2, -11.6] | 38 / 7 | 0.000 |
| humaneval parent vs threshold_0.9 | -20.1 [-27.5, -12.8] | 40 / 7 | 0.000 |
| humaneval threshold_1.0 vs threshold_0.9 | -1.2 [-3.0, 0.0] | 2 / 0 | 0.500 |

Speed (48 problems, NVIDIA GeForce RTX 4090, fp16, use_block_cache=False):

| configuration | batch | answer tok/s | speedup vs parent | calls / answer token | ms / call | calls ratio (parent / this) | time-per-call ratio (parent / this) |
|---|---|---|---|---|---|---|---|
| parent | 1 | 91.2 | 1.00 | 1.003 | 10.9 | 1.00 | 1.00 |
| parent | 4 | 279.3 | 1.00 | 0.322 | 11.1 | 1.00 | 1.00 |
| parent | 16 | 880.5 | 1.00 | 0.100 | 11.3 | 1.00 | 1.00 |
| threshold_1.0 | 1 | 78.2 | 0.86 | 1.007 | 12.7 | 1.00 | 0.86 |
| threshold_0.9 | 1 | 204.7 | 2.25 | 0.380 | 12.9 | 2.64 | 0.85 |
| threshold_0.7 | 1 | 263.9 | 2.90 | 0.300 | 12.6 | 3.34 | 0.87 |
| low_confidence_k2 | 1 | 146.2 | 1.60 | 0.538 | 12.7 | 1.86 | 0.86 |
| threshold_0.9 | 4 | 588.4 | 2.11 | 0.131 | 12.9 | 2.45 | 0.86 |
| threshold_0.9 | 16 | 1624.1 | 1.84 | 0.038 | 16.3 | 2.66 | 0.69 |
