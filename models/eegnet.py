# -*- coding: utf-8 -*-
"""EEGNet（Unlearnable-examples-for-EEG 官方实现）+ 分类头。"""
import torch
import torch.nn as nn

from .common import N_CHANS

class EEGNetClassifier(nn.Module):
    """EEGNet（Unlearnable-examples-for-EEG 官方实现）+ 分类头。"""

    def __init__(self, n_classes, seq_len, kern=64, F1=8, D=2, F2=16,
                 dropout=0.25):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.ZeroPad2d((kern // 2 - 1, kern - kern // 2, 0, 0)),
            nn.Conv2d(1, F1, (1, kern), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (N_CHANS, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.ZeroPad2d((7, 8, 0, 0)),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout))
        with torch.no_grad():
            feat = self._feat(torch.zeros(1, 1, N_CHANS, seq_len))
        self.fc = nn.Linear(feat.numel(), n_classes)

    def _feat(self, x):
        return self.block2(self.block1(x)).reshape(x.size(0), -1)

    def forward(self, x):                    # x (B, 64, T)
        return self.fc(self._feat(x.unsqueeze(1)))


