"""Yöntem 2: BiLSTM. Pencereyi baştan sona ve sondan başa okuyarak sırayı öğrenir."""
import torch
from torch import nn


class BiLSTM(nn.Module):
    def __init__(self, n_features, horizon=24, hidden=64, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden * 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, horizon),
        )

    def forward(self, x):  # x: (batch, saat, özellik)
        _, (h, _) = self.lstm(x)
        # İki yönün de pencerenin tamamını görmüş son durumu
        return self.head(torch.cat([h[0], h[1]], dim=1))
