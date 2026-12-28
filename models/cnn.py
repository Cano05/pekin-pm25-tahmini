"""Yöntem 1: 1D-CNN. Kısa süreli desenleri zaman ekseninde kayan filtrelerle yakalar."""
from torch import nn


class CNN(nn.Module):
    def __init__(self, n_features, horizon=24, filters=64, kernel=3, hidden=64, dropout=0.2):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, filters, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(filters, filters, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(filters, filters, kernel, padding=pad), nn.ReLU(),
            nn.AdaptiveAvgPool1d(12),  # zaman sırasını 12 dilimde korur, pencere boyundan bağımsız
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(filters * 12, hidden * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, horizon),
        )

    def forward(self, x):  # x: (batch, saat, özellik)
        return self.head(self.conv(x.transpose(1, 2)))
