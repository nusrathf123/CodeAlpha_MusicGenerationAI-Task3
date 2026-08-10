"""
data_utils.py
-------------
Turns raw MIDI files into (token_sequence, style_label) pairs for training,
and turns generated token sequences back into MIDI.

Token design: each token encodes "what to play" + "how long" in one symbol,
e.g. "60_0.5" (note, quarter-note-fraction) or "60.64.67_1.0" (chord).
This keeps the vocabulary compact while preserving rhythm, which a lot of
beginner tutorials drop entirely (using fixed-duration notes only).
"""
import glob
import os
import pickle
from collections import Counter

import numpy as np
from music21 import converter, note, chord, instrument

REST_TOKEN = "REST"


def midi_to_tokens(filepath):
    """Parse a MIDI file into a flat list of string tokens."""
    try:
        midi = converter.parse(filepath)
    except Exception as e:
        print(f"  [skip] could not parse {filepath}: {e}")
        return []

    parts = instrument.partitionByInstrument(midi)
    elements = parts.parts[0].recurse() if parts and parts.parts else midi.flat.notesAndRests

    tokens = []
    for el in elements:
        if isinstance(el, note.Note):
            tokens.append(f"{el.pitch.midi}_{round(float(el.quarterLength), 2)}")
        elif isinstance(el, chord.Chord):
            pitches = ".".join(str(p.midi) for p in el.pitches)
            tokens.append(f"{pitches}_{round(float(el.quarterLength), 2)}")
        elif hasattr(el, "isRest") and el.isRest:
            tokens.append(f"{REST_TOKEN}_{round(float(el.quarterLength), 2)}")
    return tokens


def build_corpus(sample_midi_dir):
    """Walk data/sample_midi/<style>/*.mid and return list of (tokens, style)."""
    corpus = []
    for style_dir in sorted(glob.glob(os.path.join(sample_midi_dir, "*"))):
        if not os.path.isdir(style_dir):
            continue
        style = os.path.basename(style_dir)
        for fp in sorted(glob.glob(os.path.join(style_dir, "*.mid"))):
            tokens = midi_to_tokens(fp)
            if len(tokens) > 8:
                corpus.append((tokens, style))
    return corpus


def build_vocab(corpus, min_count=1):
    counter = Counter()
    styles = set()
    for tokens, style in corpus:
        counter.update(tokens)
        styles.add(style)
    vocab = [t for t, c in counter.items() if c >= min_count]
    vocab = sorted(vocab)
    tok2idx = {t: i for i, t in enumerate(vocab)}
    idx2tok = {i: t for t, i in tok2idx.items()}
    style_list = sorted(styles)
    style2idx = {s: i for i, s in enumerate(style_list)}
    return tok2idx, idx2tok, style2idx


def make_sequences(corpus, tok2idx, style2idx, seq_len=32):
    """Slide a window over each piece to build (X, style_id, y) training examples."""
    X, S, y = [], [], []
    for tokens, style in corpus:
        ids = [tok2idx[t] for t in tokens if t in tok2idx]
        if len(ids) <= seq_len:
            continue
        sid = style2idx[style]
        for i in range(len(ids) - seq_len):
            X.append(ids[i:i + seq_len])
            S.append(sid)
            y.append(ids[i + seq_len])
    return np.array(X, dtype=np.int64), np.array(S, dtype=np.int64), np.array(y, dtype=np.int64)


def save_vocab(tok2idx, idx2tok, style2idx, path):
    with open(path, "wb") as f:
        pickle.dump({"tok2idx": tok2idx, "idx2tok": idx2tok, "style2idx": style2idx}, f)


def load_vocab(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["tok2idx"], d["idx2tok"], d["style2idx"]


def tokens_to_midi(tokens, out_path, tempo_bpm=110):
    """Reverse of midi_to_tokens: write a token sequence back out as a .mid file."""
    from music21 import stream, tempo as m21tempo, duration as m21duration

    s = stream.Stream()
    s.append(m21tempo.MetronomeMark(number=tempo_bpm))
    for tok in tokens:
        try:
            pitch_part, dur_part = tok.rsplit("_", 1)
            dur = float(dur_part)
        except ValueError:
            continue
        if pitch_part == REST_TOKEN:
            r = note.Rest()
            r.duration = m21duration.Duration(max(dur, 0.1))
            s.append(r)
        elif "." in pitch_part:
            pitches = [int(p) for p in pitch_part.split(".")]
            c = chord.Chord(pitches)
            c.duration = m21duration.Duration(max(dur, 0.1))
            s.append(c)
        else:
            n = note.Note(int(pitch_part))
            n.duration = m21duration.Duration(max(dur, 0.1))
            s.append(n)
    s.write("midi", fp=out_path)
    return out_path
