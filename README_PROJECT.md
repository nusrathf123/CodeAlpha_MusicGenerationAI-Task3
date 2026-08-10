# 🎵 AI Music Composer — Genre-Conditioned Attention-LSTM

**CodeAlpha Artificial Intelligence Internship — Task 3: Music Generation with AI**

An end-to-end deep learning system that composes original music in multiple
styles, with an interactive web app, music-theory-aware post-processing, and
a quality-metrics dashboard — built to go beyond the base task requirements.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ What makes this different from a basic "LSTM on MIDI" tutorial

| Feature | Basic tutorial | This project |
|---|---|---|
| Architecture | Single-layer LSTM, greedy decoding | 2-layer LSTM **+ Luong attention** over the full generated context |
| Style | One model per dataset | **One model, multiple genres** via a learned style-embedding (classical / jazz / folk) |
| Sampling | Argmax or plain temperature | **Temperature + top-p (nucleus) sampling** — avoids both repetitive loops and gibberish |
| Musicality | Raw model output only | **Music-theory quantization pass**: auto-detects the key and snaps stray notes back into scale, with an adjustable "looseness" dial |
| Rhythm | Fixed note length | Full **duration-aware tokenization** (`pitch_duration`), including chords and rests |
| Interface | Jupyter notebook / CLI only | **Interactive Streamlit web app** with live sliders, piano-roll rendering, and audio playback |
| Evaluation | None | **Quality metrics dashboard**: pitch range, note density, pitch-class variety, motif repetition |
| Portability | Needs FluidSynth + SoundFont to hear anything | **Zero-setup audio rendering** (pure sine-wave synthesis via `pretty_midi`) |
| Data | Must supply your own MIDI dataset before anything runs | **Bundled demo corpus generator** — works out of the box, swap in a real dataset any time |

---

## 🖼️ Preview

Generated piano-roll for a jazz composition (attention-LSTM output, theory-corrected):

`outputs/piano_rolls/jazz_sample.png`

Each run also produces a `.mid` file and a synthesized `.wav` you can listen to
immediately — see `outputs/generated_samples/` and `outputs/audio/`.

---

## 🏗️ How it works

```
MIDI files (data/sample_midi/<style>/*.mid)
        │
        ▼
data_utils.midi_to_tokens()      # music21 parses notes/chords/rests → "pitch_duration" tokens
        │
        ▼
build_vocab() + make_sequences() # sliding-window (context, style, next-token) training pairs
        │
        ▼
model.MusicLSTM                  # token embedding + style embedding → 2-layer LSTM → attention → softmax
        │
        ▼
train.py                         # cross-entropy training loop, best-checkpoint saving
        │
        ▼
generate.py                      # autoregressive sampling (temperature + top-p) seeded from a real excerpt
        │
        ▼
theory.py                        # detect key, quantize out-of-scale notes back into key
        │
        ▼
outputs: .mid / .wav / piano-roll .png / quality metrics
```

### Model architecture

```
tokens ──► Embedding(128) ─┐
                            ├─► concat ──► 2-layer LSTM(256) ──► Luong Attention ──► Linear ──► softmax
style  ──► Embedding(16)  ─┘                    │                      │
                                          all timestep states   context vector
```

The attention mechanism lets the network "look back" at any earlier note in
the current generation when deciding what comes next — this is what allows
motifs to reappear coherently instead of the melody drifting randomly, which
is the most common failure mode of plain LSTM generators.

---

## 📁 Project structure

```
CodeAlpha_MusicGenerationAI/
├── app.py                     # Streamlit interactive web app
├── requirements.txt
├── Dockerfile
├── data/
│   └── sample_midi/           # demo corpus (classical/, jazz/, folk/)
├── src/
│   ├── dataset_builder.py     # generates the bundled demo MIDI corpus
│   ├── data_utils.py          # MIDI ⇄ token conversion, vocab, dataset windows
│   ├── model.py                # MusicLSTM: style-conditioned attention LSTM
│   ├── train.py                # training CLI
│   ├── generate.py             # generation CLI (temperature / top-p / theory)
│   ├── theory.py                # key detection + scale quantization
│   ├── visualize.py            # piano-roll PNG rendering
│   ├── audio_render.py         # MIDI → WAV synthesis (no SoundFont needed)
│   └── metrics.py               # generated-music quality heuristics
├── checkpoints/                # trained model.pt + vocab.pkl land here
└── outputs/
    ├── generated_samples/      # .mid outputs
    ├── piano_rolls/            # .png visualizations
    └── audio/                  # .wav renders
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train (auto-generates the demo MIDI corpus on first run, ~1-2 min on CPU)
python src/train.py --epochs 40

# 3a. Generate from the command line
python src/generate.py --style jazz --length 150 --temperature 1.0 --top_p 0.9

# 3b. Or launch the interactive web app
streamlit run app.py
```

Open the printed local URL, pick a style, drag the temperature / top-p /
theory-correction sliders, click **Generate Music**, and you'll get a piano
roll, an in-browser audio player, and download buttons for the MIDI, WAV, and
PNG.

### Using a real dataset instead of the demo corpus

The bundled demo corpus (`src/dataset_builder.py`) is a small,
programmatically generated set of melodies so the whole pipeline runs with
zero downloads. For genuinely creative output, drop real MIDI files into:

```
data/sample_midi/classical/*.mid
data/sample_midi/jazz/*.mid
data/sample_midi/folk/*.mid
```

(add as many style folders as you like — the model discovers them
automatically) and re-run `python src/train.py`. Good sources: the
[MAESTRO dataset](https://magenta.tensorflow.org/datasets/maestro), the
[Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/), or the
[Nottingham folk dataset](https://github.com/jukedeck/nottingham-dataset).

---

## 🎛️ Generation controls explained

- **Temperature** — scales the logits before softmax. Low (~0.5) = safe,
  repetitive, "in the pocket". High (~1.5) = adventurous, more likely to
  wander outside the style.
- **Top-p (nucleus sampling)** — only samples from the smallest set of tokens
  whose cumulative probability exceeds `p`. This keeps high-temperature
  generation from degenerating into noise, which plain temperature sampling
  is prone to.
- **Music-theory correction** — after generation, the piece's key is
  detected from the seed excerpt and any note outside that key is snapped to
  the nearest in-key pitch. Strength `0` = raw model output, `1` = always
  correct.

---

## 📊 Evaluating output quality

`src/metrics.py` computes, for any generated token sequence:

- **Pitch range** — total spread between lowest and highest note used
- **Note density** — notes per quarter-note of time (tempo/business of the piece)
- **Unique pitch classes** — how many of the 12 chromatic pitch classes appear (melodic variety)
- **Repetition score** — fraction of repeated 4-note motifs (some repetition is good — real music reuses motifs; zero repetition tends to sound random)

These are surfaced live in the Streamlit dashboard next to every generated piece.

---

## 🧠 Design notes / what I'd improve with more time and a GPU

- Swap the LSTM for a Transformer decoder (better long-range structure on large datasets)
- Train separately-weighted per-instrument tracks for multi-track (not just melody) generation
- Replace the sine-wave synth with FluidSynth + a proper SoundFont for realistic playback
- Add a discriminator (GAN-style) or reward model for reinforcement-learning-based fine-tuning toward "more musical" output, per the original task's suggestion of GANs

---

## 🙏 Acknowledgements

Built for the **CodeAlpha Artificial Intelligence Internship**, Task 3
(Music Generation with AI). Uses [music21](https://web.mit.edu/music21/) for
MIDI parsing/writing, [PyTorch](https://pytorch.org/) for the model, and
[Streamlit](https://streamlit.io/) for the UI.
