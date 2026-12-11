# LM 5 metrics: lm5_eval_B_win2048_noeot

40 files from `lm5_eval_B_win2048_noeot`, 0.5s CPU.

Parse errors 0, empty scores 1, share of files with key 'none' 0.125.

| metric | n | mean | p10 | p50 | p90 |
|---|---|---|---|---|---|
| 4 tracks | 40 | 2.975 | 1.9 | 3.0 | 4.0 |
| 4 drum tracks | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 notes | 40 | 206.05 | 67.5 | 199.0 | 444.3 |
| 4 notes per beat | 39 | 4.1023 | 1.2082 | 3.125 | 7.8496 |
| beats | 40 | 51.7625 | 31.988 | 50.0 | 64.4 |
| 1 range: notes out of range | 39 | 0.0293 | 0.0 | 0.0 | 0.0701 |
| 1 range: tracks >10% out of range | 39 | 0.0363 | 0.0 | 0.0 | 0.05 |
| 2 role: drums | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: bass | 39 | 0.1183 | 0.0 | 0.0 | 0.333 |
| 2 role: chord | 39 | 0.1196 | 0.0 | 0.0 | 0.333 |
| 2 role: melody | 39 | 0.3551 | 0.0 | 0.333 | 0.667 |
| 2 role: other | 39 | 0.4068 | 0.0 | 0.333 | 1.0 |
| 2 has drums | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 has bass | 39 | 0.3333 | 0.0 | 0.0 | 1.0 |
| 2 has chord | 39 | 0.3077 | 0.0 | 0.0 | 1.0 |
| 2 has melody | 39 | 0.7179 | 0.0 | 1.0 | 1.0 |
| 2 bass+chord+melody present | 39 | 0.0513 | 0.0 | 0.0 | 0.0 |
| 3a dissonant pair share | 35 | 0.0847 | 0.0129 | 0.061 | 0.159 |
| 3a consonant pair share | 35 | 0.9153 | 0.841 | 0.939 | 0.9871 |
| 3b key fit (mean track) | 35 | 0.95 | 0.8688 | 0.9894 | 1.0 |
| 3b key fit (worst track) | 35 | 0.8808 | 0.712 | 0.975 | 1.0 |
| 3b key fit (pooled) | 35 | 0.9651 | 0.8861 | 0.9924 | 1.0 |
| 3c bass on chord | 4 | 0.4434 | 0.1 | 0.5045 | 0.738 |
| 3d onset alignment | 35 | 0.7353 | 0.3262 | 0.8263 | 1.0 |
| aux pairs sampled | 39 | 238.3846 | 4.0 | 117.0 | 716.4 |
| aux bass-chord onsets | 39 | 2.3077 | 0.0 | 0.0 | 0.6 |
| aux track pairs | 39 | 3.4872 | 0.8 | 3.0 | 6.0 |

Ranges and definitions: docstring of `lm5_metrics.py`.