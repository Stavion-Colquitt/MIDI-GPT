# LM 5 metrics: lm5_eval_A_win2048_constrained

40 files from `lm5_eval_A_win2048_constrained`, 0.4s CPU.

Parse errors 0, empty scores 1, share of files with key 'none' 0.025.

| metric | n | mean | p10 | p50 | p90 |
|---|---|---|---|---|---|
| 4 tracks | 40 | 3.3 | 2.0 | 3.0 | 5.0 |
| 4 drum tracks | 40 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 notes | 40 | 245.075 | 89.8 | 193.5 | 493.0 |
| 4 notes per beat | 39 | 4.9475 | 2.2252 | 4.172 | 9.175 |
| beats | 40 | 51.5655 | 32.0 | 48.0 | 66.2 |
| 1 range: notes out of range | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 1 range: tracks >10% out of range | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: drums | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 role: bass | 39 | 0.0773 | 0.0 | 0.0 | 0.333 |
| 2 role: chord | 39 | 0.0931 | 0.0 | 0.0 | 0.333 |
| 2 role: melody | 39 | 0.3731 | 0.0 | 0.333 | 0.667 |
| 2 role: other | 39 | 0.4564 | 0.0 | 0.4 | 1.0 |
| 2 has drums | 39 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2 has bass | 39 | 0.2564 | 0.0 | 0.0 | 1.0 |
| 2 has chord | 39 | 0.2821 | 0.0 | 0.0 | 1.0 |
| 2 has melody | 39 | 0.8205 | 0.0 | 1.0 | 1.0 |
| 2 bass+chord+melody present | 39 | 0.0513 | 0.0 | 0.0 | 0.0 |
| 3a dissonant pair share | 37 | 0.0818 | 0.0053 | 0.057 | 0.2005 |
| 3a consonant pair share | 37 | 0.9182 | 0.7995 | 0.943 | 0.9947 |
| 3b key fit (mean track) | 39 | 0.9273 | 0.7993 | 0.961 | 1.0 |
| 3b key fit (worst track) | 39 | 0.8656 | 0.6813 | 0.938 | 1.0 |
| 3b key fit (pooled) | 39 | 0.9223 | 0.7813 | 0.9704 | 1.0 |
| 3c bass on chord | 2 | 1.0 | 1.0 | 1.0 | 1.0 |
| 3d onset alignment | 37 | 0.8161 | 0.6 | 0.8601 | 1.0 |
| aux pairs sampled | 39 | 345.4359 | 29.2 | 153.0 | 746.0 |
| aux bass-chord onsets | 39 | 2.1795 | 0.0 | 0.0 | 0.0 |
| aux track pairs | 39 | 4.5385 | 1.0 | 3.0 | 10.0 |

Ranges and definitions: docstring of `lm5_metrics.py`.