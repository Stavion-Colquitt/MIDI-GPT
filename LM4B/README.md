# MIDI GPT LM 4B

Code, evaluation and results for **MIDI GPT LM 4B**: MIDI GPT LM 4 (the same 43.1M-parameter model, 12 layers,
8 heads, d_model 512, context 2,048, same tokenizer and control vocabulary) after a tempo-stratified fine-tune of
2,000 steps, plus a tempo-lock post-process that writes the requested tempo into the generated file. Key, instrument
and density control are unchanged.

- Weights: [huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM4B)
  (**CC BY-NC 4.0**, non-commercial, because the training data includes GigaMIDI).
- Full description, evaluation tables and limitations: [MODEL_CARD.md](MODEL_CARD.md).
- Code in this repository: MIT ([LICENSE](LICENSE)). Weights are not stored in git.

Headline result against LM 4 on the same 60 seeded requests: tempo within 10% 52.5% -> 66.7% from the model alone
(100% with the tempo lock, which is true by construction), exact key 64.4% -> 61.7%, all requested instruments
present 50.8% -> 50.0%, paired validation loss +0.0011 worse (1.0987 -> 1.0998, 95% CI +0.0006 to +0.0016). Tempo
following is bought at a small cost in key, instruments and validation loss.

## Layout

| file | what it does |
|---|---|
| `train_lm4_tempo.py`, `lm4_tempo_stats.py` | the tempo-stratified fine-tune and the tempo statistics it is built from |
| `eval_lm4.py` | the 60-request control evaluation (patched to take `--out`) |
| `eval_lm4_inject.py`, `eval_lm4_forced.py` | the injected-tempo and forced-tempo experiments |
| `val_compare_lm4b.py` | paired validation-loss comparison against LM 4 |
| `diag_instruments.py`, `diag_parts.py`, `diag_forced_tempo.py` | diagnostics: instrument following, part and track structure, forced-tempo runs |
| `midi_postprocess.py` | quantisation, tempo lock and cleanup of generated MIDI |
| `export_hf_lm4b.py`, `hf_push_lm4b.py` | package the checkpoint and upload it to Hugging Face |
| `model.py`, `lm3_vocab.py`, `tokenizer.json`, `generate.py`, `config.json`, `check_midi.py` | model, control vocabulary, tokenizer, generator, config and checker (unchanged from LM 4) |
| `results/` | raw output: `eval_step2000_*`, `inject_step2000_*`, `inject_lm4_*`, `forced_*`, `val_compare_lm4_vs_lm4b.json`, `midi_postprocess_report.md`, `diag_*` |
| `examples/` | six generated songs, plus `failures/` with the two lowest-scoring ones |

Paths in the scripts point at the author's machine (`D:\Datasets\...`); edit them before re-running.

## What we learned

- The 121.3 BPM pile-up is partly MidiTok's decoder default of 121.29 BPM when the model emits no Tempo token.
  Much of the "tempo error" in LM 3 and LM 4 is a missing token rather than a wrong one.
- Masking tempo tokens during fine-tuning did not help.
- Injecting a tempo opener made tempo exact but cost about 10 points of instrument following.
- About 7 to 8% of notes are duplicates after 16th-note quantisation, so quantisation is optional.

AI-assisted with Claude; creative and technical decisions are Stavion's.
