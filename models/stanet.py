# -*- coding: utf-8 -*-
"""STAnet：Keras 官方版 PyTorch 复刻（空间/时间注意力）。输入 (B,64,T)。"""
import math

import torch
import torch.nn as nn

from .common import N_CHANS

class STANetClassifier(nn.Module):
    """Keras 原版复刻（STAnet/model.py，time_len=窗秒数）。

    BN(通道) -> 空间注意力(官方 my_se_dense 六层：Conv2D(10,1×1)+ELU →
    对 10 个滤波器 max 池 → Dropout → Dense(8)+ELU → Dropout → Dense(64)+ELU，
    逐块通道权重广播回乘) -> Conv1D(5,k5)+MaxPool(4)
    -> 时间注意力(k/q: Linear50, v: Linear(5*sb),
    softmax(kq^T/sqrt(sample_len))v，sample_len=128×窗秒（官方 Keras 口径）)
    -> Flatten-Dropout(0.5)-Dense(n)。
    注：官方仓库 my_se_dense 的 Permute+MaxPool2D((1,10)) 按字面维度不自洽，
    此处采用官方层序列的唯一维度闭合解释（max 池作用于 10 个滤波器维），
    见论文附录说明。
    """

    def __init__(self, n_classes, seq_len, fs=128):
        super().__init__()
        time_len = max(1, round(seq_len / fs))
        self.sb = time_len                    # sa_block_num
        self.T = seq_len
        self.C = N_CHANS
        self.nblk = seq_len // self.sb
        self.bn = nn.BatchNorm1d(N_CHANS)
        # 空间注意力（官方 my_se_dense）
        self.sa_conv = nn.Conv2d(self.sb, 10, kernel_size=1)   # 官方 Conv2D(10,1×1)
        self.sa = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(N_CHANS, 8), nn.ELU(),
            nn.Dropout(0.5), nn.Linear(8, N_CHANS), nn.ELU())
        # CNN
        self.conv = nn.Conv1d(N_CHANS, 5, 5, padding='same')
        self.pool = nn.MaxPool1d(4)
        d = 5 * self.sb
        self.ta_k = nn.Sequential(nn.Dropout(0.5), nn.Linear(d, 50),
                                  nn.ELU())
        self.ta_q = nn.Sequential(nn.Dropout(0.5), nn.Linear(d, 50),
                                  nn.ELU())
        self.ta_v = nn.Sequential(nn.Dropout(0.5), nn.Linear(d, d),
                                  nn.Tanh())
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear((seq_len // 4 // self.sb) * d, n_classes)

    def forward(self, x):                    # (B, 64, T)
        x = self.bn(x)                       # BN 通道维
        B = x.shape[0]
        blk = x.reshape(B, N_CHANS, self.nblk, self.sb)
        # —— 空间注意力（官方 my_se_dense 前两层）——
        h = blk.permute(0, 3, 2, 1)          # (B, sb, nblk, C)：Keras channels_last 的 NCHW 等价
        h = torch.nn.functional.elu(self.sa_conv(h))   # (B, 10, nblk, C)，官方 Conv2D(10,1×1)+elu
        h = h.max(dim=1).values              # 对 10 个滤波器 max 池 → (B, nblk, C)
        # —— 空间注意力（官方后四层：Dropout-Dense(8)-Dropout-Dense(64)，SE 门控）——
        w = self.sa(h)                       # (B, nblk, C)
        x = blk.permute(0, 2, 3, 1)          # (B, nblk, sb, C)
        y = x * w.unsqueeze(2)               # 官方 w*x：逐块通道权重广播（含 sb 维）
        x = y.permute(0, 3, 1, 2).reshape(B, N_CHANS, self.T)
        x = self.pool(torch.tanh(self.conv(x)))     # (B, 5, T/4)
        x = x.reshape(B, 5 * self.sb, -1).transpose(1, 2)  # (B, T', d)
        k, q, v = self.ta_k(x), self.ta_q(x), self.ta_v(x)
        # 与官方 Keras 一致：按原始窗采样数缩放 w = kq^T / sqrt(sample_len)，
        # sample_len = FS×窗秒（自适应窗长；注意不是池化后的序列长，也不是 d_k=50）
        attn = torch.softmax(k @ q.transpose(1, 2) / math.sqrt(self.T), dim=1)
        x = (attn @ v).flatten(1)
        return self.out(self.drop(x))


