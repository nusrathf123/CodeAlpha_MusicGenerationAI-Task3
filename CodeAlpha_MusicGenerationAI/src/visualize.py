"""
visualize.py
------------
Renders a token sequence as a piano-roll PNG using matplotlib.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def tokens_to_piano_roll(tokens, out_path, title="Generated Piano Roll"):
    fig, ax = plt.subplots(figsize=(12, 5))
    t = 0.0
    min_p, max_p = 128, 0

    colors = {"single": "#5B8DEF", "chord": "#F4A259", "rest": None}

    for tok in tokens:
        try:
            pitch_part, dur_part = tok.rsplit("_", 1)
            dur = float(dur_part)
        except ValueError:
            continue

        if pitch_part == "REST":
            t += dur
            continue

        pitches = [int(p) for p in pitch_part.split(".")]
        kind = "chord" if len(pitches) > 1 else "single"
        for p in pitches:
            min_p, max_p = min(min_p, p), max(max_p, p)
            rect = patches.Rectangle((t, p - 0.4), max(dur - 0.05, 0.02), 0.8,
                                      facecolor=colors[kind], edgecolor="black", linewidth=0.3)
            ax.add_patch(rect)
        t += dur

    pad = 3
    ax.set_xlim(0, max(t, 1))
    ax.set_ylim(max(min_p - pad, 0), max_p + pad)
    ax.set_xlabel("Time (quarter notes)")
    ax.set_ylabel("MIDI pitch")
    ax.set_title(title)
    ax.grid(alpha=0.25, linestyle="--")

    legend_handles = [
        patches.Patch(facecolor="#5B8DEF", label="Single note"),
        patches.Patch(facecolor="#F4A259", label="Chord"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
