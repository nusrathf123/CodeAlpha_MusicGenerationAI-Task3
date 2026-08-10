"""
train.py
--------
CLI training loop. Example:

    python src/train.py --epochs 40 --seq_len 32 --batch_size 64

Builds the demo corpus automatically if data/sample_midi is empty.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from data_utils import build_corpus, build_vocab, make_sequences, save_vocab
from dataset_builder import build_demo_corpus
from model import MusicLSTM

ROOT = os.path.join(os.path.dirname(__file__), "..")
SAMPLE_MIDI_DIR = os.path.join(ROOT, "data", "sample_midi")
CKPT_DIR = os.path.join(ROOT, "checkpoints")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seq_len", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)

    if not os.path.isdir(SAMPLE_MIDI_DIR) or not os.listdir(SAMPLE_MIDI_DIR):
        print("No MIDI data found -- generating demo corpus...")
        build_demo_corpus(SAMPLE_MIDI_DIR)

    print("Parsing MIDI corpus...")
    corpus = build_corpus(SAMPLE_MIDI_DIR)
    print(f"  {len(corpus)} pieces parsed")

    tok2idx, idx2tok, style2idx = build_vocab(corpus)
    print(f"  vocab size: {len(tok2idx)} | styles: {list(style2idx.keys())}")
    save_vocab(tok2idx, idx2tok, style2idx, os.path.join(CKPT_DIR, "vocab.pkl"))

    X, S, y = make_sequences(corpus, tok2idx, style2idx, seq_len=args.seq_len)
    print(f"  {len(X)} training windows")
    if len(X) == 0:
        raise RuntimeError("No training sequences produced -- add more/longer MIDI files.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = TensorDataset(torch.tensor(X), torch.tensor(S), torch.tensor(y))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    model = MusicLSTM(
        vocab_size=len(tok2idx),
        n_styles=max(len(style2idx), 1),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Training on {device} for {args.epochs} epochs...")
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_correct, total_n = 0.0, 0, 0
        for xb, sb, yb in dl:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad()
            logits, _ = model(xb, sb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            total_loss += loss.item() * len(xb)
            total_correct += (logits.argmax(-1) == yb).sum().item()
            total_n += len(xb)

        avg_loss = total_loss / total_n
        acc = total_correct / total_n
        sched.step(avg_loss)
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"  epoch {epoch:3d}/{args.epochs} | loss {avg_loss:.4f} | acc {acc:.3f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "model_state": model.state_dict(),
                "vocab_size": len(tok2idx),
                "n_styles": len(style2idx),
                "embed_dim": args.embed_dim,
                "hidden_dim": args.hidden_dim,
                "n_layers": args.n_layers,
                "seq_len": args.seq_len,
            }, os.path.join(CKPT_DIR, "model.pt"))

    print(f"Done. Best loss {best_loss:.4f}. Checkpoint saved to {CKPT_DIR}/model.pt")


if __name__ == "__main__":
    main()
