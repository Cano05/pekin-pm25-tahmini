"""Yöntem 3: CNN-BiLSTM. CNN'in çıkardığı kısa desenleri BiLSTM sırayla okur (attention yok)."""
import torch
from torch import nn


class CNNBiLSTM(nn.Module):
    def __init__(self, n_features, horizon=24, filters=64, kernel=3, hidden=64, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, filters, kernel, padding=kernel // 2), nn.ReLU(), nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(filters, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden * 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, horizon),
        )

    def forward(self, x):  # x: (batch, saat, özellik)
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        _, (h, _) = self.lstm(z)
        return self.head(torch.cat([h[0], h[1]], dim=1))
