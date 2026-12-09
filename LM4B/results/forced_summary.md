# LM 4 control-following eval (FORCED TEMPO)

- checkpoint: `best.pt`
- requests: 60, 1536 tokens each, seed = request index, top_k 50, temperature 0.9, context 2048
- forced tempo: every generated token carrying a Tempo_* base token is masked unless its value is the nearest grid step (40 + k*210/31) to the requested BPM

## Overall


**All requests** (60 requests, 60 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 51.7% |
| tempo event present in file | 100.0% |
| exact key | 53.3% |
| key allowing relative major/minor | 61.7% |
| all requested instruments present | 43.3% |
| instrument recall (mean) | 75.1% |
| instrument precision (mean) | 98.2% |
| density_bin exact | 46.7% |
| density_bin within 1 | 90.0% |
| mean beats generated | 174.4 |
| mean tracks | 2.8 |


## By requested tempo range


**70-84 BPM** (13 requests, 13 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 30.8% |
| tempo event present in file | 100.0% |
| exact key | 46.2% |
| key allowing relative major/minor | 61.5% |
| all requested instruments present | 15.4% |
| instrument recall (mean) | 59.0% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 30.8% |
| density_bin within 1 | 84.6% |
| mean beats generated | 166.4 |
| mean tracks | 2.2 |


**85-99 BPM** (3 requests, 3 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 66.7% |
| tempo event present in file | 100.0% |
| exact key | 33.3% |
| key allowing relative major/minor | 66.7% |
| all requested instruments present | 0.0% |
| instrument recall (mean) | 47.2% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 33.3% |
| density_bin within 1 | 100.0% |
| mean beats generated | 197.2 |
| mean tracks | 1.7 |


**100-114 BPM** (10 requests, 10 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 50.0% |
| tempo event present in file | 100.0% |
| exact key | 70.0% |
| key allowing relative major/minor | 80.0% |
| all requested instruments present | 70.0% |
| instrument recall (mean) | 86.7% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 50.0% |
| density_bin within 1 | 100.0% |
| mean beats generated | 194.7 |
| mean tracks | 3.0 |


**115-129 BPM** (4 requests, 4 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 50.0% |
| key allowing relative major/minor | 75.0% |
| all requested instruments present | 50.0% |
| instrument recall (mean) | 81.2% |
| instrument precision (mean) | 93.8% |
| density_bin exact | 50.0% |
| density_bin within 1 | 100.0% |
| mean beats generated | 205.2 |
| mean tracks | 3.0 |


**130-149 BPM** (16 requests, 16 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 50.0% |
| tempo event present in file | 100.0% |
| exact key | 50.0% |
| key allowing relative major/minor | 50.0% |
| all requested instruments present | 56.2% |
| instrument recall (mean) | 83.9% |
| instrument precision (mean) | 96.2% |
| density_bin exact | 50.0% |
| density_bin within 1 | 75.0% |
| mean beats generated | 153.6 |
| mean tracks | 3.4 |


**150-174 BPM** (14 requests, 14 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 57.1% |
| tempo event present in file | 100.0% |
| exact key | 57.1% |
| key allowing relative major/minor | 57.1% |
| all requested instruments present | 42.9% |
| instrument recall (mean) | 76.2% |
| instrument precision (mean) | 98.2% |
| density_bin exact | 57.1% |
| density_bin within 1 | 100.0% |
| mean beats generated | 177.3 |
| mean tracks | 2.8 |


## By key mode


**major keys** (34 requests, 34 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 52.9% |
| tempo event present in file | 100.0% |
| exact key | 67.6% |
| key allowing relative major/minor | 76.5% |
| all requested instruments present | 52.9% |
| instrument recall (mean) | 82.4% |
| instrument precision (mean) | 97.5% |
| density_bin exact | 44.1% |
| density_bin within 1 | 91.2% |
| mean beats generated | 186.5 |
| mean tracks | 3.0 |



**minor keys** (26 requests, 26 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 50.0% |
| tempo event present in file | 100.0% |
| exact key | 34.6% |
| key allowing relative major/minor | 42.3% |
| all requested instruments present | 30.8% |
| instrument recall (mean) | 65.7% |
| instrument precision (mean) | 99.0% |
| density_bin exact | 50.0% |
| density_bin within 1 | 88.5% |
| mean beats generated | 158.5 |
| mean tracks | 2.5 |
