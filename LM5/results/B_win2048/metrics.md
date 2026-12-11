# LM 5 metrics: lm5_eval_B_win2048

40 files from `lm5_eval_B_win2048`, 0.5s CPU.

Parse errors 0, empty scores 1, share of files with key 'none' 0.125.

| metric | n | mean | p10 | p50 | p90 |
|---|---|---|---|---|---|
| 4 tracks | 40 | 2.925 | 1.9 | 3.0 | 4.0 |
| 4 drum tracks | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 notes | 40 | 194.075 | 27.9 | 171.0 | 456.8 |
| 4 notes per beat | 39 | 4.2927 | 1.3434 | 3.125 | 8.0 |
| beats | 40 | 46.2717 | 13.8 | 48.0 | 68.362 |
| 1 range: notes out of range | 39 | 0.0269 | 0.0 | 0.0 | 0.0214 |
| 1 range: tracks >10% out of range | 39 | 0.0278 | 0.0 | 0.0 | 0.0 |
| 2 role: drums | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: bass | 39 | 0.1098 | 0.0 | 0.0 | 0.333 |
| 2 role: chord | 39 | 0.1196 | 0.0 | 0.0 | 0.333 |
| 2 role: melody | 39 | 0.3594 | 0.0 | 0.333 | 0.667 |
| 2 role: other | 39 | 0.4111 | 0.0 | 0.333 | 1.0 |
| 2 has drums | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 has bass | 39 | 0.3077 | 0.0 | 0.0 | 1.0 |
| 2 has chord | 39 | 0.3077 | 0.0 | 0.0 | 1.0 |
| 2 has melody | 39 | 0.6923 | 0.0 | 1.0 | 1.0 |
| 2 bass+chord+melody present | 39 | 0.0513 | 0.0 | 0.0 | 0.0 |
| 3a dissonant pair share | 35 | 0.0859 | 0.0072 | 0.0667 | 0.159 |
| 3a consonant pair share | 35 | 0.9141 | 0.841 | 0.9333 | 0.9928 |
| 3b key fit (mean track) | 35 | 0.9484 | 0.8688 | 0.9894 | 1.0 |
| 3b key fit (worst track) | 35 | 0.8829 | 0.712 | 0.9773 | 1.0 |
| 3b key fit (pooled) | 35 | 0.9695 | 0.929 | 0.9941 | 1.0 |
| 3c bass on chord | 4 | 0.4189 | 0.1 | 0.5 | 0.673 |
| 3d onset alignment | 35 | 0.7482 | 0.4325 | 0.8263 | 1.0 |
| aux pairs sampled | 39 | 222.7436 | 4.0 | 120.0 | 649.2 |
| aux bass-chord onsets | 39 | 1.8974 | 0.0 | 0.0 | 0.6 |
| aux track pairs | 39 | 3.3333 | 0.8 | 3.0 | 6.0 |

Ranges and definitions: docstring of `lm5_metrics.py`.