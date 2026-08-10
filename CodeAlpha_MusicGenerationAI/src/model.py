"""
model.py
--------
An LSTM music model with two upgrades over the "vanilla LSTM" tutorial version:

1. Style conditioning: a learned genre embedding (classical/jazz/folk) is
   fused into every timestep, so one model can generate in multiple styles
   instead of needing a separate model per genre.
2. Luong-style attention over the LSTM's own hidden states, so the next-note
   prediction can look back at any earlier point in the melody (motif reuse)
   instead of relying only on the final hidden state.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, n_styles, embed_dim=128, style_dim=16,
                 hidden_dim=256, n_layers=2, dropout=0.3):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.style_embed = nn.Embedding(max(n_styles, 1), style_dim)

        self.lstm = nn.LSTM(
            input_size=embed_dim + style_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.attn_W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, style_id):
        # x: (B, T) token ids   style_id: (B,)
        tok = self.token_embed(x)                                   # (B,T,E)
        sty = self.style_embed(style_id).unsqueeze(1).expand(-1, x.size(1), -1)  # (B,T,S)
        inp = torch.cat([tok, sty], dim=-1)

        hs, (h_n, c_n) = self.lstm(inp)          # hs: (B,T,H)
        query = h_n[-1]                          # (B,H) final layer's last hidden state

        # Luong-style dot attention over all timesteps
        scores = torch.bmm(self.attn_W(hs), query.unsqueeze(2)).squeeze(2)  # (B,T)
        attn_weights = F.softmax(scores, dim=1)                              # (B,T)
        context = torch.bmm(attn_weights.unsqueeze(1), hs).squeeze(1)        # (B,H)

        combined = torch.tanh(self.combine(torch.cat([context, query], dim=-1)))
        combined = self.dropout(combined)
        logits = self.out(combined)              # (B, vocab)
        return logits, attn_weights
