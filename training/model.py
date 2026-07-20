"""频率回归模型: 180 点 → 频率 (轻量版)"""
import torch.nn as nn

class FreqRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 6, 3, padding=1), nn.BatchNorm1d(6), nn.ReLU(), nn.MaxPool1d(2),  # 180→90
            nn.Conv1d(6, 10, 3, padding=1), nn.BatchNorm1d(10), nn.ReLU(), nn.MaxPool1d(2),  # 90→45
            nn.Conv1d(10, 14, 3, padding=1), nn.BatchNorm1d(14), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(14, 8), nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(-1)

    def get_param_count(self):
        return sum(p.numel() for p in self.parameters())
