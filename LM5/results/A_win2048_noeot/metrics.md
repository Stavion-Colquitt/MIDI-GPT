# LM 5 metrics: lm5_eval_A_win2048_noeot

40 files from `lm5_eval_A_win2048_noeot`, 0.6s CPU.

Parse errors 0, empty scores 2, share of files with key 'none' 0.05.

| metric | n | mean | p10 | p50 | p90 |
|---|---|---|---|---|---|
| 4 tracks | 40 | 3.175 | 2.0 | 3.0 | 5.0 |
| 4 drum tracks | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 notes | 40 | 231.8 | 49.5 | 178.5 | 493.0 |
| 4 notes per beat | 38 | 4.8668 | 2.0064 | 3.9375 | 9.1331 |
| beats | 40 | 50.0655 | 32.0 | 48.0 | 66.2 |
| 1 range: notes out of range | 38 | 0.0 | 0.0 | 0.0 | 0.0 |
| 1 range: tracks >10% out of range | 38 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: drums | 38 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: bass | 38 | 0.0793 | 0.0 | 0.0 | 0.333 |
| 2 role: chord | 38 | 0.1022 | 0.0 | 0.0 | 0.333 |
| 2 role: melody | 38 | 0.3658 | 0.0 | 0.333 | 0.667 |
| 2 role: other | 38 | 0.4526 | 0.0 | 0.3665 | 1.0 |
| 2 has drums | 38 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 has bass | 38 | 0.2632 | 0.0 | 0.0 | 1.0 |
| 2 has chord | 38 | 0.3158 | 0.0 | 0.0 | 1.0 |
| 2 has melody | 38 | 0.8158 | 0.0 | 1.0 | 1.0 |
| 2 bass+chord+melody present | 38 | 0.0526 | 0.0 | 0.0 | 0.0 |
| 3a dissonant pair share | 36 | 0.0896 | 0.0044 | 0.0547 | 0.2108 |
| 3a consonant pair share | 36 | 0.9104 | 0.7892 | 0.9453 | 0.9955 |
| 3b key fit (mean track) | 38 | 0.9308 | 0.7961 | 0.9658 | 1.0 |
| 3b key fit (worst track) | 38 | 0.8727 | 0.6726 | 0.9424 | 1.0 |
| 3b key fit (pooled) | 38 | 0.9271 | 0.7808 | 0.9708 | 1.0 |
| 3c bass on chord | 2 | 1.0 | 1.0 | 1.0 | 1.0 |
| 3d onset alignment | 36 | 0.8261 | 0.5961 | 0.875 | 1.0 |
| aux pairs sampled | 38 | 335.8947 | 16.1 | 152.0 | 751.5 |
| aux bass-chord onsets | 38 | 2.2368 | 0.0 | 0.0 | 0.0 |
| aux track pairs | 38 | 4.2632 | 1.0 | 3.0 | 10.0 |

Ranges and definitions: docstring of `lm5_metrics.py`.