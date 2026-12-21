# -*- coding: utf-8 -*-
"""MBSSFCC：官方 Keras（Conv3D+ConvLSTM2D）PyTorch 复刻。
输入 5 频段 log 功率拓扑图 (B,5,32,32)。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class _ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(self, x, h, c):
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class MBSSFCCClassifier(nn.Module):
    """MBSSFCC（SSF-CNN 的多频段 DE + ConvLSTM 改进版），按官方 Keras
    代码（MBSSFCC/main.py）PyTorch 复刻。

    输入 (B, 5, 32, 32)：5 频段 log2 功率拓扑图（官方 to_alpha* 口径）。
    Conv3D(32,3x3x3)+BN+ReLU -> ConvLSTM2D(32,3x3, 输入dropout0.3,
    5 个频段作为时间步, 取末态) -> Flatten -> Dense512+BN+ReLU+Drop0.3
    -> Dense32+BN+ReLU -> Dense(n)。
    官方 l2(0.01) 正则未逐层加（由全局 weight_decay 代替）。
    """

    def __init__(self, n_classes, seq_len=None):
        super().__init__()
        self.conv3d = nn.Conv3d(1, 32, (3, 3, 3), padding=1)
        self.bn3d = nn.BatchNorm3d(32)
        self.cell = _ConvLSTMCell(32, 32)
        self.drop_in = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32 * 32 * 32, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, n_classes)

    def forward(self, x):                    # (B, 5, 32, 32)
        x = F.relu(self.bn3d(self.conv3d(x.unsqueeze(1))))  # (B,32,5,32,32)
        h = c = None
        for t in range(x.shape[2]):          # 频段作为时间步
            xt = self.drop_in(x[:, :, t])
            if h is None:
                h = torch.zeros_like(xt)
                c = torch.zeros_like(xt)
            h, c = self.cell(xt, h, c)
        x = h.flatten(1)                     # (B, 32*32*32)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = F.relu(self.bn2(self.fc2(x)))
        return self.out(x)


