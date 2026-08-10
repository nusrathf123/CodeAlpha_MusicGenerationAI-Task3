"""
dataset_builder.py
-------------------
Builds a small, multi-genre demo MIDI corpus using music21's generative
primitives (scales, chord progressions, rhythmic templates). This exists so
the project is fully runnable out-of-the-box with zero external downloads.

For real results, drop your own .mid files into data/sample_midi/<style>/
(e.g. data/sample_midi/classical/, data/sample_midi/jazz/, data/sample_midi/folk/)
and re-run training -- the pipeline does not care where the MIDI came from.

Recommended real datasets to swap in later:
  - MAESTRO (classical piano)        https://magenta.tensorflow.org/datasets/maestro
  - Lakh MIDI Dataset (multi-genre)  https://colinraffel.com/projects/lmd/
  - Nottingham (folk)                https://github.com/jukedeck/nottingham-dataset
"""
import os
import random
from music21 import stream, note, chord, meter, tempo, key, duration

random.seed(42)

STYLES = ["classical", "jazz", "folk"]

SCALES = {
    "classical": ["C", "G", "D", "F", "A"],          # major keys, stepwise motion
    "jazz":      ["C", "Bb", "Eb", "F"],              # ii-V-I friendly keys
    "folk":      ["G", "D", "C"],                     # simple pentatonic-leaning
}

CHORD_PROGRESSIONS = {
    "classical": [[0, 4, 5, 3], [0, 5, 3, 4]],         # I-V-vi-IV, I-vi-IV-V (scale degrees)
    "jazz":      [[1, 4, 0], [1, 4, 0, 5]],            # ii-V-I, ii-V-I-vi
    "folk":      [[0, 3, 4, 0], [0, 4, 0]],            # I-IV-V-I
}

RHYTHMS = {
    "classical": [1.0, 1.0, 0.5, 0.5, 1.0],
    "jazz":      [0.5, 0.25, 0.25, 0.5, 0.75, 0.25],
    "folk":      [1.0, 0.5, 0.5, 1.0],
}


def _major_scale_pitches(tonic_name, octave_base=4):
    k = key.Key(tonic_name, "major")
    return [p.midi for p in k.pitches][:7]


def _make_piece(style, n_measures=16, seed_offset=0):
    rnd = random.Random(hash(style) + seed_offset)
    tonic = rnd.choice(SCALES[style])
    scale_pitches = _major_scale_pitches(tonic)
    progression = rnd.choice(CHORD_PROGRESSIONS[style])
    rhythm_pool = RHYTHMS[style]

    s = stream.Stream()
    s.append(tempo.MetronomeMark(number=rnd.choice([90, 100, 110, 120, 132])))
    s.append(meter.TimeSignature("4/4"))

    beats_per_measure = 4.0
    for m in range(n_measures):
        degree = progression[m % len(progression)]
        triad = [scale_pitches[degree % 7],
                 scale_pitches[(degree + 2) % 7],
                 scale_pitches[(degree + 4) % 7]]
        beat_used = 0.0
        while beat_used < beats_per_measure:
            dur = rnd.choice(rhythm_pool)
            dur = min(dur, beats_per_measure - beat_used)
            if rnd.random() < 0.18 and style != "jazz":
                # occasional chord stab for classical/folk
                c = chord.Chord([p + 12 for p in triad])
                c.duration = duration.Duration(dur)
                s.append(c)
            else:
                # melodic note: walk around the current triad +/- passing tones
                base = rnd.choice(triad)
                jitter = rnd.choice([-2, -1, 0, 0, 1, 2])
                pitch_val = base + 12 + jitter
                n = note.Note(pitch_val)
                n.duration = duration.Duration(dur)
                s.append(n)
            beat_used += dur
    return s


def build_demo_corpus(out_dir, pieces_per_style=6, n_measures=16):
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for style in STYLES:
        style_dir = os.path.join(out_dir, style)
        os.makedirs(style_dir, exist_ok=True)
        for i in range(pieces_per_style):
            piece = _make_piece(style, n_measures=n_measures, seed_offset=i)
            fname = f"{style}_{i:02d}.mid"
            fpath = os.path.join(style_dir, fname)
            piece.write("midi", fp=fpath)
            manifest.append((fpath, style))
    return manifest


if __name__ == "__main__":
    m = build_demo_corpus(os.path.join(os.path.dirname(__file__), "..", "data", "sample_midi"))
    print(f"Generated {len(m)} demo MIDI files across styles: {STYLES}")
