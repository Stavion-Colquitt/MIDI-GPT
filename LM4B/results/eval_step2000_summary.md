# LM 4 control-following eval

- checkpoint: `latest.pt`
- requests: 60, 1536 tokens each, seed = request index, top_k 50, temperature 0.9, context 2048

## Overall


**All requests** (60 requests, 60 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 66.7% |
| exact key | 61.7% |
| key allowing relative major/minor | 63.3% |
| all requested instruments present | 50.0% |
| instrument recall (mean) | 81.8% |
| instrument precision (mean) | 98.8% |
| density_bin exact | 41.7% |
| density_bin within 1 | 95.0% |
| mean beats generated | 158.5 |
| mean tracks | 3.0 |


## By requested tempo range


**70-84 BPM** (13 requests, 13 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 53.8% |
| exact key | 61.5% |
| key allowing relative major/minor | 61.5% |
| all requested instruments present | 46.2% |
| instrument recall (mean) | 77.6% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 30.8% |
| density_bin within 1 | 92.3% |
| mean beats generated | 134.0 |
| mean tracks | 2.9 |


**85-99 BPM** (3 requests, 3 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 66.7% |
| exact key | 33.3% |
| key allowing relative major/minor | 33.3% |
| all requested instruments present | 0.0% |
| instrument recall (mean) | 61.1% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 33.3% |
| density_bin within 1 | 100.0% |
| mean beats generated | 157.0 |
| mean tracks | 2.0 |


**100-114 BPM** (10 requests, 10 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 50.0% |
| exact key | 60.0% |
| key allowing relative major/minor | 60.0% |
| all requested instruments present | 60.0% |
| instrument recall (mean) | 81.7% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 50.0% |
| density_bin within 1 | 100.0% |
| mean beats generated | 167.1 |
| mean tracks | 2.8 |


**115-129 BPM** (4 requests, 4 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| exact key | 75.0% |
| key allowing relative major/minor | 75.0% |
| all requested instruments present | 50.0% |
| instrument recall (mean) | 87.5% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 50.0% |
| density_bin within 1 | 100.0% |
| mean beats generated | 215.8 |
| mean tracks | 3.5 |


**130-149 BPM** (16 requests, 16 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 87.5% |
| exact key | 68.8% |
| key allowing relative major/minor | 68.8% |
| all requested instruments present | 50.0% |
| instrument recall (mean) | 83.9% |
| instrument precision (mean) | 98.4% |
| density_bin exact | 37.5% |
| density_bin within 1 | 93.8% |
| mean beats generated | 166.0 |
| mean tracks | 3.1 |


**150-174 BPM** (14 requests, 14 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 57.1% |
| exact key | 57.1% |
| key allowing relative major/minor | 64.3% |
| all requested instruments present | 57.1% |
| instrument recall (mean) | 86.3% |
| instrument precision (mean) | 96.4% |
| density_bin exact | 50.0% |
| density_bin within 1 | 92.9% |
| mean beats generated | 150.5 |
| mean tracks | 3.4 |


## By key mode


**major keys** (34 requests, 34 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 73.5% |
| exact key | 67.6% |
| key allowing relative major/minor | 67.6% |
| all requested instruments present | 47.1% |
| instrument recall (mean) | 81.4% |
| instrument precision (mean) | 98.5% |
| density_bin exact | 47.1% |
| density_bin within 1 | 97.1% |
| mean beats generated | 179.2 |
| mean tracks | 3.0 |



**minor keys** (26 requests, 26 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 57.7% |
| exact key | 53.8% |
| key allowing relative major/minor | 57.7% |
| all requested instruments present | 53.8% |
| instrument recall (mean) | 82.4% |
| instrument precision (mean) | 99.0% |
| density_bin exact | 34.6% |
| density_bin within 1 | 92.3% |
| mean beats generated | 131.5 |
| mean tracks | 3.1 |
