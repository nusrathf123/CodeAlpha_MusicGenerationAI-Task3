"""
metrics.py
----------
Simple, dependency-free heuristics for judging whether generated output is
"musical" -- useful for a dashboard and for comparing sampling settings.

- pitch_range: highest - lowest MIDI pitch used (too small = boring, too big = erratic)
- note_density: notes per quarter-note of elapsed time
- unique_pitch_classes: how many of the 12 pitch classes appear (variety)
- repetition_score: fraction of 4-token windows that repeat elsewhere (motif reuse,
  some repetition is good -- real music repeats motifs; zero repetition sounds random)
"""
from collections import Counter


def _parse(tokens):
    parsed = []
    for tok in tokens:
        try:
            pitch_part, dur_part = tok.rsplit("_", 1)
            dur = float(dur_part)
        except ValueError:
            continue
        if pitch_part == "REST":
            parsed.append((None, dur))
        else:
            pitches = [int(p) for p in pitch_part.split(".")]
            parsed.append((pitches, dur))
    return parsed


def compute_metrics(tokens):
    parsed = _parse(tokens)
    all_pitches = [p for pitches, _ in parsed if pitches for p in pitches]
    total_time = sum(dur for _, dur in parsed)
    note_events = sum(1 for pitches, _ in parsed if pitches)

    if not all_pitches:
        return {"pitch_range": 0, "note_density": 0.0, "unique_pitch_classes": 0,
                "repetition_score": 0.0, "n_notes": 0}

    pitch_range = max(all_pitches) - min(all_pitches)
    note_density = note_events / total_time if total_time > 0 else 0.0
    unique_pcs = len({p % 12 for p in all_pitches})

    window = 4
    grams = [tuple(tokens[i:i + window]) for i in range(len(tokens) - window)]
    counts = Counter(grams)
    repeated = sum(c for c in counts.values() if c > 1)
    repetition_score = repeated / len(grams) if grams else 0.0

    return {
        "pitch_range": pitch_range,
        "note_density": round(note_density, 3),
        "unique_pitch_classes": unique_pcs,
        "repetition_score": round(repetition_score, 3),
        "n_notes": note_events,
    }
