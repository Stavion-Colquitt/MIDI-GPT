# LM 5 request metrics, variant A

39 requests (* seed 4242), ckpt `checkpoints_lm5_A_base\best.pt`, 4 blocks, dry_run False

| metric | value |
|---|---|
| mean_parts_asked | 3.897 |
| mean_parts_written | 3.282 |
| share_parts_exact | 0.590 |
| share_all_families_present | 0.000 |
| share_tempo_within_10pct | 1.000 |
| mean_in_key_scale_share | 0.881 |
| mean_tonic_share | 0.239 |
| mean_notes | 238.513 |

| req | parts | families missing | tempo | in-key | notes |
|---|---|---|---|---|---|
| 0 | 4/4 | Brass, Guitar, Strings | 121.29004087474378 | 1.00 | 438 |
| 2 | 4/4 | Ensemble, Guitar, Organ | 87.41895534348365 | 0.86 | 151 |
| 3 | 2/3 | Pipe, SynthFX, SynthPad | 141.61297174821215 | 0.67 | 12 |
| 4 | 3/4 | Brass, Percussive, Reed | 73.87097449358369 | 0.94 | 438 |
| 5 | 4/4 | Strings, SynthFX, SynthPad | 107.74197950747549 | 0.95 | 149 |
| 6 | 2/4 | Brass, Pipe, SFX | 168.70993139129456 | 0.99 | 237 |
| 7 | 2/3 | Brass, Percussive, Reed | 128.06502288095075 | 0.67 | 143 |
| 8 | 5/5 | ChromPerc, Ethnic, Pipe, Strings, SynthFX | 128.06502288095075 | 0.83 | 145 |
| 9 | 3/3 | Organ, Percussive, Strings | 121.29004087474378 | 1.00 | 243 |
| 10 | 5/5 | Brass, Organ, SFX, Strings | 168.70993139129456 | 1.00 | 267 |
| 11 | 3/3 | Guitar, SynthFX, SynthPad | 73.87097449358369 | 0.69 | 206 |
| 12 | 4/5 | Brass, Ethnic, SFX, Strings, SynthPad | 134.83903590089332 | 0.96 | 270 |
| 13 | 3/3 | Ethnic, Reed, SynthFX | 121.29004087474378 | 0.98 | 450 |
| 14 | 4/4 | Ensemble, Ethnic, Pipe, SynthFX | 148.38703295181378 | 0.99 | 134 |
| 15 | 3/5 | Organ, SynthFX, SynthPad | 87.41895534348365 | 0.99 | 134 |
| 16 | 3/3 | Ensemble, Percussive | 100.96794604272964 | 0.76 | 135 |
| 17 | 2/4 | Ensemble, Pipe, SFX, SynthFX | 148.38703295181378 | 1.00 | 178 |
| 18 | 0/3 | Piano, SynthFX, SynthPad | 155.16104423382768 | 0.00 | 0 |
| 19 | 5/5 | Brass, ChromPerc, Percussive | 80.64505289643428 | 0.94 | 493 |
| 20 | 3/3 | Percussive, SynthFX | 100.96794604272964 | 0.99 | 270 |
| 21 | 5/5 | Ensemble, Organ, Reed, SynthFX | 128.06502288095075 | 0.96 | 190 |
| 22 | 1/3 | Ensemble, SFX, SynthFX | 100.96794604272964 | 0.79 | 393 |
| 23 | 3/3 | Percussive, Strings | 148.38703295181378 | 0.81 | 79 |
| 24 | 3/3 | ChromPerc, Ethnic, Guitar | 134.83903590089332 | 0.57 | 138 |
| 25 | 5/5 | Ethnic, Percussive, SFX, SynthFX | 107.74197950747549 | 1.00 | 91 |
| 26 | 5/5 | Brass, Pipe, Reed, SFX | 134.83903590089332 | 0.97 | 432 |
| 27 | 3/5 | Brass, ChromPerc, Guitar, Organ, SynthPad | 94.1940365755444 | 0.85 | 197 |
| 28 | 2/4 | Brass, Reed, SynthPad | 80.64505289643428 | 0.63 | 169 |
| 29 | 3/3 | Pipe | 73.87097449358369 | 0.99 | 380 |
| 30 | 4/4 | Guitar, Percussive, Strings | 155.16104423382768 | 0.83 | 203 |
| 31 | 4/5 | ChromPerc, Organ, Pipe | 128.06502288095075 | 1.00 | 179 |
| 32 | 4/4 | Brass, Percussive, Strings, SynthFX | 94.1940365755444 | 1.00 | 553 |
| 33 | 3/4 | Brass, Ensemble, Guitar, Strings | 155.16104423382768 | 0.95 | 553 |
| 34 | 5/5 | ChromPerc, Guitar, Percussive, Reed, SFX | 100.96794604272964 | 1.00 | 242 |
| 35 | 3/4 | Guitar, Percussive, Pipe, Reed | 114.51605515093216 | 1.00 | 177 |
| 36 | 2/3 | Bass, ChromPerc, Percussive | 155.16104423382768 | 0.98 | 45 |
| 37 | 3/4 | Brass, Guitar, SFX, SynthFX | 141.61297174821215 | 0.91 | 493 |
| 38 | 3/3 | Brass, Organ, Reed | 87.41895534348365 | 0.99 | 173 |
| 39 | 3/3 | Brass, Ensemble | 134.83903590089332 | 0.94 | 122 |
