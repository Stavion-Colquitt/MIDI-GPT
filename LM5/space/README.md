---
title: MIDI GPT LM 5 (A vs B)
emoji: 🎼
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: cc-by-nc-4.0
short_description: Test two 43M MIDI GPTs (LM 5 A and B) in your browser
models:
  - Stavion-Colquitt/MIDI-GPT-LM5-A
  - Stavion-Colquitt/MIDI-GPT-LM5-B
---

# MIDI GPT LM 5: A vs B

A small research test page for the two LM 5 models, 43M-parameter GPTs trained from scratch on Lakh MIDI and GigaMIDI.
They write a song in 4-bar blocks, all instruments of a block together.

- **A** is told only the role of each part (lead, bass, chords, drums, other). The instruments are assigned afterwards
  from your list, and each part is octave-shifted into its instrument's range.
- **B** is told the lead first and the role and instrument family of every part.

Pick a model (or both, same request), a tempo, key, time signature, density and instruments, and the page writes the
song, draws it, plays it and lets you download the `.mid`. Everything runs in your browser: each model is exported to
ONNX (with a KV cache, fp16 weights, 95 MB) and runs in WebAssembly via onnxruntime-web, the REMI+BPE decoding and the
block/part decoding are a JavaScript port of the Python code (checked note-for-note against it), and playback uses
SpessaSynth with the GeneralUser GS soundfont. Nothing is sent to a server.

Notes on how it runs here:

- The song stays inside the model's 2,048-token window, so it is about 2 to 5 blocks of 4 bars.
- The end-of-song token is blocked, so you get the number of blocks you ask for (or until the window is full).
- Sampling is top-k 50, adjustable temperature, whole vocabulary, same as the Python evaluation.

Weights and demo: CC BY-NC 4.0 (non-commercial), because GigaMIDI is. Models:
[LM 5 A](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-A), [LM 5 B](https://huggingface.co/Stavion-Colquitt/MIDI-GPT-LM5-B).

Credits: Lakh MIDI Dataset (Colin Raffel, CC BY 4.0); GigaMIDI (CC BY-NC 4.0); GeneralUser GS by S. Christian Collins
(license in `GeneralUser-GS-LICENSE.txt`); SpessaSynth (Apache-2.0, `SPESSASYNTH-LICENSE.txt`); onnxruntime-web (MIT).
AI-assisted with Claude; creative and technical decisions are Stavion's.
