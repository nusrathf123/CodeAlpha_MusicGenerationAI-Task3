"""
theory.py
---------
Lightweight music-theory-aware post-processing. The raw LSTM output can wander
outside the key it started in; this snaps stray notes back onto the detected
scale, which noticeably improves how "musical" the output sounds without
touching the model architecture. This is the kind of pass a human composer
does automatically and most tutorial projects skip entirely.
"""
from music21 import stream, note, chord, pitch as m21pitch


def detect_key_from_tokens(tokens):
    """Best-effort key detection from a token sequence's pitch content."""
    s = stream.Stream()
    for tok in tokens:
        try:
            pitch_part, dur_part = tok.rsplit("_", 1)
        except ValueError:
            continue
        if pitch_part == "REST":
            continue
        if "." in pitch_part:
            pitches = [int(p) for p in pitch_part.split(".")]
            s.append(chord.Chord(pitches))
        else:
            s.append(note.Note(int(pitch_part)))
    if len(s.notes) == 0:
        return None
    try:
        return s.analyze("key")
    except Exception:
        return None


def _nearest_scale_pitch(midi_val, scale_pcs):
    """Move midi_val to the nearest pitch class in scale_pcs, keeping octave."""
    pc = midi_val % 12
    if pc in scale_pcs:
        return midi_val
    best = min(scale_pcs, key=lambda p: min(abs(p - pc), 12 - abs(p - pc)))
    diff = best - pc
    if diff > 6:
        diff -= 12
    if diff < -6:
        diff += 12
    return midi_val + diff


def quantize_to_key(tokens, detected_key, strength=1.0):
    """
    Snap out-of-scale pitches onto the nearest scale tone.
    strength in [0,1]: 1.0 = always snap, 0.0 = never snap (pass-through),
    values in between snap only some notes (adds controllable "looseness").
    """
    if detected_key is None:
        return tokens
    scale_pcs = {p.pitchClass for p in detected_key.pitches}

    out = []
    for i, tok in enumerate(tokens):
        try:
            pitch_part, dur_part = tok.rsplit("_", 1)
        except ValueError:
            out.append(tok)
            continue

        if pitch_part == "REST":
            out.append(tok)
            continue

        # deterministic pseudo-random gate based on position, for reproducibility
        gate = ((i * 2654435761) % 1000) / 1000.0
        if gate > strength:
            out.append(tok)
            continue

        if "." in pitch_part:
            pitches = [int(p) for p in pitch_part.split(".")]
            snapped = [_nearest_scale_pitch(p, scale_pcs) for p in pitches]
            out.append(".".join(str(p) for p in snapped) + "_" + dur_part)
        else:
            snapped = _nearest_scale_pitch(int(pitch_part), scale_pcs)
            out.append(f"{snapped}_{dur_part}")
    return out
