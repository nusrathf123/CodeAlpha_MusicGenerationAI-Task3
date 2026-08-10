"""
generate.py
-----------
Generates new music from a trained checkpoint.

Features beyond a bare argmax/greedy decoder:
  - Temperature control (creativity dial)
  - Top-p (nucleus) sampling (avoids the "random gibberish" failure mode of
    plain temperature sampling at high temperatures)
  - Style conditioning (classical / jazz / folk, or whatever styles were
    present in the training corpus)
  - Optional music-theory quantization pass to keep output in-key

CLI example:
    python src/generate.py --style jazz --length 120 --temperature 1.0 --top_p 0.9
"""
import argparse
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from data_utils import load_vocab, build_corpus, tokens_to_midi
from model import MusicLSTM
from theory import detect_key_from_tokens, quantize_to_key

ROOT = os.path.join(os.path.dirname(__file__), "..")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
SAMPLE_MIDI_DIR = os.path.join(ROOT, "data", "sample_midi")


def load_model(device="cpu"):
    ckpt = torch.load(os.path.join(CKPT_DIR, "model.pt"), map_location=device, weights_only=False)
    model = MusicLSTM(
        vocab_size=ckpt["vocab_size"],
        n_styles=ckpt["n_styles"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        n_layers=ckpt["n_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["seq_len"]


def top_p_filter(logits, top_p):
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)
    remove = cum_probs > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits[remove] = -float("inf")
    out = torch.full_like(logits, -float("inf"))
    out.scatter_(-1, sorted_idx, sorted_logits)
    return out


def get_seed_sequence(tok2idx, seq_len, style=None):
    """Pull a real seed window from the training corpus so generation starts
    from a musically valid context rather than random tokens."""
    corpus = build_corpus(SAMPLE_MIDI_DIR)
    if style:
        corpus = [c for c in corpus if c[1] == style] or corpus
    tokens, _ = random.choice(corpus)
    ids = [tok2idx[t] for t in tokens if t in tok2idx]
    if len(ids) < seq_len:
        ids = (ids * (seq_len // max(len(ids), 1) + 1))[:seq_len]
    start = random.randint(0, max(len(ids) - seq_len, 0))
    return ids[start:start + seq_len]


def generate(style="classical", length=120, temperature=1.0, top_p=0.9,
             theory_strength=0.6, seed=None, device="cpu"):
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    tok2idx, idx2tok, style2idx = load_vocab(os.path.join(CKPT_DIR, "vocab.pkl"))
    if style not in style2idx:
        style = list(style2idx.keys())[0]
    style_id = style2idx[style]

    model, seq_len = load_model(device)
    context = get_seed_sequence(tok2idx, seq_len, style)
    generated_ids = list(context)

    style_tensor = torch.tensor([style_id], device=device)

    with torch.no_grad():
        for _ in range(length):
            window = generated_ids[-seq_len:]
            x = torch.tensor([window], device=device)
            logits, attn = model(x, style_tensor)
            logits = logits.squeeze(0) / max(temperature, 1e-5)
            logits = top_p_filter(logits, top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            generated_ids.append(next_id)

    new_tokens = [idx2tok[i] for i in generated_ids[len(context):]]

    if theory_strength > 0:
        key_est = detect_key_from_tokens([idx2tok[i] for i in context])
        new_tokens = quantize_to_key(new_tokens, key_est, strength=theory_strength)

    return new_tokens, style


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="classical")
    ap.add_argument("--length", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--theory_strength", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "generated_samples", "generated.mid"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, style = generate(
        style=args.style, length=args.length, temperature=args.temperature,
        top_p=args.top_p, theory_strength=args.theory_strength, seed=args.seed, device=device,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tokens_to_midi(tokens, args.out)
    print(f"Generated {len(tokens)} tokens in style '{style}' -> {args.out}")


if __name__ == "__main__":
    main()
