# LM 4 control-following eval

- checkpoint: `best.pt`
- requests: 60, 1536 tokens each, seed = request index, top_k 50, temperature 0.9, context 2048

## Overall


**All requests** (60 requests, 59 decoded)

| metric | rate |
|---|---|
| decoded | 98.3% |
| tempo within 10% | 52.5% |
| exact key | 64.4% |
| key allowing relative major/minor | 71.2% |
| all requested instruments present | 50.8% |
| instrument recall (mean) | 78.8% |
| instrument precision (mean) | 98.0% |
| density_bin exact | 39.0% |
| density_bin within 1 | 89.8% |
| mean beats generated | 184.3 |
| mean tracks | 3.1 |


## By requested tempo range


**70-84 BPM** (13 requests, 13 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 46.2% |
| exact key | 46.2% |
| key allowing relative major/minor | 53.8% |
| all requested instruments present | 23.1% |
| instrument recall (mean) | 62.2% |
| instrument precision (mean) | 97.4% |
| density_bin exact | 23.1% |
| density_bin within 1 | 84.6% |
| mean beats generated | 202.7 |
| mean tracks | 2.3 |


**85-99 BPM** (3 requests, 3 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 33.3% |
| exact key | 100.0% |
| key allowing relative major/minor | 100.0% |
| all requested instruments present | 33.3% |
| instrument recall (mean) | 69.4% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 66.7% |
| density_bin within 1 | 100.0% |
| mean beats generated | 190.2 |
| mean tracks | 2.7 |


**100-114 BPM** (10 requests, 9 decoded)

| metric | rate |
|---|---|
| decoded | 90.0% |
| tempo within 10% | 33.3% |
| exact key | 33.3% |
| key allowing relative major/minor | 55.6% |
| all requested instruments present | 44.4% |
| instrument recall (mean) | 76.9% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 33.3% |
| density_bin within 1 | 88.9% |
| mean beats generated | 250.4 |
| mean tracks | 2.6 |


**115-129 BPM** (4 requests, 4 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 100.0% |
| exact key | 75.0% |
| key allowing relative major/minor | 100.0% |
| all requested instruments present | 75.0% |
| instrument recall (mean) | 87.5% |
| instrument precision (mean) | 100.0% |
| density_bin exact | 25.0% |
| density_bin within 1 | 100.0% |
| mean beats generated | 228.5 |
| mean tracks | 3.0 |


**130-149 BPM** (16 requests, 16 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 62.5% |
| exact key | 87.5% |
| key allowing relative major/minor | 87.5% |
| all requested instruments present | 68.8% |
| instrument recall (mean) | 88.5% |
| instrument precision (mean) | 96.2% |
| density_bin exact | 50.0% |
| density_bin within 1 | 81.2% |
| mean beats generated | 144.6 |
| mean tracks | 3.8 |


**150-174 BPM** (14 requests, 14 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 50.0% |
| exact key | 64.3% |
| key allowing relative major/minor | 64.3% |
| all requested instruments present | 57.1% |
| instrument recall (mean) | 83.9% |
| instrument precision (mean) | 98.2% |
| density_bin exact | 42.9% |
| density_bin within 1 | 100.0% |
| mean beats generated | 156.1 |
| mean tracks | 3.4 |


## By key mode


**major keys** (34 requests, 33 decoded)

| metric | rate |
|---|---|
| decoded | 97.1% |
| tempo within 10% | 60.6% |
| exact key | 69.7% |
| key allowing relative major/minor | 78.8% |
| all requested instruments present | 63.6% |
| instrument recall (mean) | 84.8% |
| instrument precision (mean) | 98.2% |
| density_bin exact | 33.3% |
| density_bin within 1 | 93.9% |
| mean beats generated | 187.0 |
| mean tracks | 3.2 |



**minor keys** (26 requests, 26 decoded)

| metric | rate |
|---|---|
| decoded | 100.0% |
| tempo within 10% | 42.3% |
| exact key | 57.7% |
| key allowing relative major/minor | 61.5% |
| all requested instruments present | 34.6% |
| instrument recall (mean) | 71.2% |
| instrument precision (mean) | 97.8% |
| density_bin exact | 46.2% |
| density_bin within 1 | 84.6% |
| mean beats generated | 180.9 |
| mean tracks | 2.9 |
