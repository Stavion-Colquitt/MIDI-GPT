# LM 4 control-following eval (FORCED TEMPO)

- checkpoint: `latest.pt`
- requests: 60, 1536 tokens each, seed = request index, top_k 50, temperature 0.9, context 2048
- forced tempo: every generated token carrying a Tempo_* base token is masked unless its value is the nearest grid step (40 + k*210/31) to the requested BPM

## Overall


**All requests** (60 requests, 60 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 61.7% |
| key allowing relative major/minor | 68.3% |
| all requested instruments present | 40.0% |
| instrument recall (mean) | 75.1% |
| instrument precision (mean) | 96.8% |
| density_bin exact | 48.3% |
| density_bin within 1 | 90.0% |
| mean beats generated | 166.3 |
| mean tracks | 3.0 |


## By requested tempo range


**70-84 BPM** (13 requests, 13 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 69.2% |
| key allowing relative major/minor | 69.2% |
| all requested instruments present | 46.2% |
| instrument recall (mean) | 73.1% |
| instrument precision (mean) | 98.1% |
| density_bin exact | 53.8% |
| density_bin within 1 | 92.3% |
| mean beats generated | 145.3 |
| mean tracks | 2.8 |


**85-99 BPM** (3 requests, 3 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 66.7% |
| key allowing relative major/minor | 100.0% |
| all requested instruments present | 0.0% |
| instrument recall (mean) | 69.5% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 66.7% |
| density_bin within 1 | 66.7% |
| mean beats generated | 260.9 |
| mean tracks | 2.3 |


**100-114 BPM** (10 requests, 10 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 70.0% |
| key allowing relative major/minor | 80.0% |
| all requested instruments present | 40.0% |
| instrument recall (mean) | 71.7% |
| instrument precision (mean) | 88.5% |
| density_bin exact | 30.0% |
| density_bin within 1 | 90.0% |
| mean beats generated | 143.3 |
| mean tracks | 3.4 |


**115-129 BPM** (4 requests, 4 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 50.0% |
| key allowing relative major/minor | 50.0% |
| all requested instruments present | 25.0% |
| instrument recall (mean) | 64.6% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 0.0% |
| density_bin within 1 | 75.0% |
| mean beats generated | 154.4 |
| mean tracks | 2.2 |


**130-149 BPM** (16 requests, 16 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 56.2% |
| key allowing relative major/minor | 68.8% |
| all requested instruments present | 43.8% |
| instrument recall (mean) | 77.1% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 50.0% |
| density_bin within 1 | 87.5% |
| mean beats generated | 186.8 |
| mean tracks | 2.9 |


**150-174 BPM** (14 requests, 14 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 57.1% |
| key allowing relative major/minor | 57.1% |
| all requested instruments present | 42.9% |
| instrument recall (mean) | 81.6% |
| instrument precision (mean) | 96.4% |
| density_bin exact | 64.3% |
| density_bin within 1 | 100.0% |
| mean beats generated | 161.8 |
| mean tracks | 3.4 |


## By key mode


**major keys** (34 requests, 34 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 70.6% |
| key allowing relative major/minor | 73.5% |
| all requested instruments present | 41.2% |
| instrument recall (mean) | 75.2% |
| instrument precision (mean) | 97.1% |
| density_bin exact | 50.0% |
| density_bin within 1 | 91.2% |
| mean beats generated | 181.7 |
| mean tracks | 2.9 |



**minor keys** (26 requests, 26 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 50.0% |
| key allowing relative major/minor | 61.5% |
| all requested instruments present | 38.5% |
| instrument recall (mean) | 75.0% |
| instrument precision (mean) | 96.5% |
| density_bin exact | 46.2% |
| density_bin within 1 | 88.5% |
| mean beats generated | 146.1 |
| mean tracks | 3.2 |
