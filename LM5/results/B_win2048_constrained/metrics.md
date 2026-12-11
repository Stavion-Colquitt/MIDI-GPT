# LM 5 metrics: lm5_eval_B_win2048_constrained

40 files from `lm5_eval_B_win2048_constrained`, 0.5s CPU.

Parse errors 0, empty scores 0, share of files with key 'none' 0.1.

| metric | n | mean | p10 | p50 | p90 |
|---|---|---|---|---|---|
| 4 tracks | 40 | 3.125 | 2.0 | 3.0 | 4.1 |
| 4 drum tracks | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 notes | 40 | 223.225 | 79.7 | 200.0 | 456.8 |
| 4 notes per beat | 40 | 4.3852 | 1.3512 | 3.479 | 8.15 |
| beats | 40 | 53.7437 | 32.0 | 48.75 | 64.4 |
| 1 range: notes out of range | 40 | 0.0286 | 0.0 | 0.0 | 0.063 |
| 1 range: tracks >10% out of range | 40 | 0.0354 | 0.0 | 0.0 | 0.025 |
| 2 role: drums | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: bass | 40 | 0.1328 | 0.0 | 0.0 | 0.3497 |
| 2 role: chord | 40 | 0.1216 | 0.0 | 0.0 | 0.333 |
| 2 role: melody | 40 | 0.3346 | 0.0 | 0.333 | 0.667 |
| 2 role: other | 40 | 0.4108 | 0.0 | 0.333 | 1.0 |
| 2 has drums | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 has bass | 40 | 0.375 | 0.0 | 0.0 | 1.0 |
| 2 has chord | 40 | 0.325 | 0.0 | 0.0 | 1.0 |
| 2 has melody | 40 | 0.7 | 0.0 | 1.0 | 1.0 |
| 2 bass+chord+melody present | 40 | 0.075 | 0.0 | 0.0 | 0.0 |
| 3a dissonant pair share | 37 | 0.0837 | 0.0146 | 0.061 | 0.1584 |
| 3a consonant pair share | 37 | 0.9163 | 0.8416 | 0.939 | 0.9854 |
| 3b key fit (mean track) | 36 | 0.949 | 0.8691 | 0.9867 | 1.0 |
| 3b key fit (worst track) | 36 | 0.8795 | 0.7233 | 0.9719 | 1.0 |
| 3b key fit (pooled) | 36 | 0.9648 | 0.8923 | 0.9895 | 1.0 |
| 3c bass on chord | 5 | 0.3833 | 0.0572 | 0.3333 | 0.7291 |
| 3d onset alignment | 37 | 0.7356 | 0.352 | 0.8 | 1.0 |
| aux pairs sampled | 40 | 269.775 | 8.6 | 118.5 | 763.8 |
| aux bass-chord onsets | 40 | 2.6 | 0.0 | 0.0 | 4.1 |
| aux track pairs | 40 | 3.675 | 1.0 | 3.0 | 6.4 |

Ranges and definitions: docstring of `lm5_metrics.py`.