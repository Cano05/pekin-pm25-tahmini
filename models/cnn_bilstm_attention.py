"""Yöntem 4 (önerilen hibrit): CNN-BiLSTM-Attention.

cnn_bilstm.py ile tek fark attention katmanıdır: BiLSTM'in her saat için ürettiği
çıktılar ağırlıklandırılıp toplanır ve son duruma eklenir.
"""
import torch
from torch import nn


class Attention(nn.Module):
    """Toplamsal (Bahdanau) attention: puan = v · tanh(W·saat_çıktısı + U·özet)."""

    def __init__(self, size):
        super().__init__()
        self.W = nn.Linear(size, size, bias=False)
        self.U = nn.Linear(size, size)
        self.v = nn.Linear(size, 1, bias=False)

    def forward(self, outputs, summary):
        score = self.v(torch.tanh(self.W(outputs) + self.U(summary).unsqueeze(1)))
        weights = score.softmax(dim=1)  # saatler üzerinde toplamı 1
        return (weights * outputs).sum(dim=1), weights.squeeze(-1)


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, n_features, horizon=24, filters=64, kernel=3, hidden=64, dropout=0.2):
        super().__init__()
        # Dolgu sayesinde zaman boyu korunur; attention ağırlıkları gerçek saatlere denk gelir.
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, filters, kernel, padding=kernel // 2), nn.ReLU(), nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(filters, hidden, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden * 4, hidden * 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, horizon),
        )

    def forward(self, x, return_weights=False):  # x: (batch, saat, özellik)
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        outputs, (h, _) = self.lstm(z)
        summary = torch.cat([h[0], h[1]], dim=1)
        context, weights = self.attention(outputs, summary)
        y = self.head(torch.cat([summary, context], dim=1))
        return (y, weights) if return_weights else y
