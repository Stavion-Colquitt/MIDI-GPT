# LM 4 control-following eval (FORCED TEMPO)

- checkpoint: `best.pt`
- requests: 60, 1536 tokens each, seed = request index, top_k 50, temperature 0.9, context 2048
- forced tempo: every generated token carrying a Tempo_* base token is masked unless its value is the nearest grid step (40 + k*210/31) to the requested BPM

## Overall


**All requests** (60 requests, 60 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 96.7% |
| tempo event present in file | 100.0% |
| exact key | 55.0% |
| key allowing relative major/minor | 61.7% |
| all requested instruments present | 38.3% |
| instrument recall (mean) | 71.4% |
| instrument precision (mean) | 98.0% |
| density_bin exact | 56.7% |
| density_bin within 1 | 90.0% |
| mean beats generated | 179.4 |
| mean tracks | 2.8 |


## By requested tempo range


**70-84 BPM** (13 requests, 13 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 92.3% |
| tempo event present in file | 100.0% |
| exact key | 53.8% |
| key allowing relative major/minor | 61.5% |
| all requested instruments present | 30.8% |
| instrument recall (mean) | 57.7% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 46.2% |
| density_bin within 1 | 92.3% |
| mean beats generated | 161.3 |
| mean tracks | 2.0 |


**85-99 BPM** (3 requests, 3 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 66.7% |
| key allowing relative major/minor | 66.7% |
| all requested instruments present | 33.3% |
| instrument recall (mean) | 55.5% |
| instrument precision (mean) | 83.3% |
| density_bin exact | 66.7% |
| density_bin within 1 | 100.0% |
| mean beats generated | 128.2 |
| mean tracks | 3.3 |


**100-114 BPM** (10 requests, 10 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 30.0% |
| key allowing relative major/minor | 60.0% |
| all requested instruments present | 40.0% |
| instrument recall (mean) | 73.3% |
| instrument precision (mean) | 97.5% |
| density_bin exact | 30.0% |
| density_bin within 1 | 70.0% |
| mean beats generated | 172.0 |
| mean tracks | 2.6 |


**115-129 BPM** (4 requests, 4 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 75.0% |
| key allowing relative major/minor | 75.0% |
| all requested instruments present | 25.0% |
| instrument recall (mean) | 79.2% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 50.0% |
| density_bin within 1 | 100.0% |
| mean beats generated | 230.6 |
| mean tracks | 3.5 |


**130-149 BPM** (16 requests, 16 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 93.8% |
| tempo event present in file | 100.0% |
| exact key | 56.2% |
| key allowing relative major/minor | 56.2% |
| all requested instruments present | 43.8% |
| instrument recall (mean) | 72.9% |
| instrument precision (mean) | 98.8% |
| density_bin exact | 68.8% |
| density_bin within 1 | 93.8% |
| mean beats generated | 217.1 |
| mean tracks | 2.8 |


**150-174 BPM** (14 requests, 14 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| tempo event present in file | 100.0% |
| exact key | 64.3% |
| key allowing relative major/minor | 64.3% |
| all requested instruments present | 42.9% |
| instrument recall (mean) | 82.2% |
| instrument precision (mean) | 98.2% |
| density_bin exact | 71.4% |
| density_bin within 1 | 92.9% |
| mean beats generated | 154.8 |
| mean tracks | 3.3 |


## By key mode


**major keys** (34 requests, 34 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 97.1% |
| tempo event present in file | 100.0% |
| exact key | 52.9% |
| key allowing relative major/minor | 55.9% |
| all requested instruments present | 47.1% |
| instrument recall (mean) | 75.0% |
| instrument precision (mean) | 99.4% |
| density_bin exact | 61.8% |
| density_bin within 1 | 88.2% |
| mean beats generated | 187.3 |
| mean tracks | 2.9 |



**minor keys** (26 requests, 26 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 96.2% |
| tempo event present in file | 100.0% |
| exact key | 57.7% |
| key allowing relative major/minor | 69.2% |
| all requested instruments present | 26.9% |
| instrument recall (mean) | 66.7% |
| instrument precision (mean) | 96.2% |
| density_bin exact | 50.0% |
| density_bin within 1 | 92.3% |
| mean beats generated | 169.1 |
| mean tracks | 2.7 |
