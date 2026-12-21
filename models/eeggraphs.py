# -*- coding: utf-8 -*-
"""EEG-Graphs Net（Cai et al., TBME 2024）按论文复现（无官方代码）。

默认参数取自论文 Table I 搜索网格内的实测较优点：注意力隐层 8、谱滤波器 J=10、
分类器隐层 16、FC Dropout(0.25)。复现与调优细节见类注释。
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn

from .common import N_CHANS
import torch.nn.functional as F


class EEGGraphsNetClassifier(nn.Module):
    """EEG-Graphs Net（Cai et al., TBME 2024）按论文复现与网格调优。

    结构（论文 Fig.1 / Algorithm 1）：
    1) 通道注意力：R = 时间均值 (N,)；sigmoid 门控 m = σ(fc2(relu(fc1(R))))，
       V' = V ⊙ m（沿时间广播）；
    2) 谱图卷积：L = D - A，特征分解 L = UΛU^T（预计算）；
       J=10 个滤波器，各学 N 个谱系数 θ_j，输出_j = U diag(θ_j) U^T V'；
    3) 分类器：对滤波后信号做 log 方差池化（时间维）-> (J,N)=640 维
       -> fc(640->16->n_classes)，全连接层间加 Dropout(0.25)。

    与论文的对照及补齐说明（含 seed1 2s clean 实测）：
    - 邻接矩阵 A：论文称按 10-20 标准连接初始化；此处用 vendor/locs_orig.mat
      的 3D 电极坐标建 kNN(k=3) 对称二值图（所有被试共享同一固定图）；
    - 注意力门控：论文 Eq.(2) 为 m = w2(tanh(w1 R + b1)) + b2（无外层 sigmoid）。
      实测无界线性掩码在 16 人 pooled 原始 EEG 上会放大尺度漂移（val 63.1%），
      而 sigmoid 门控更稳定（val 72.6%），故保留 sigmoid；
    - 时间池化：论文用时间均值池化，但线性谱滤波后的时间均值对零均值 EEG 恒近 0，
      此处改为 log 方差池化 + BatchNorm（可稳定训练）；
    - Table I 网格调优：默认 J=10、注意力隐层 8、分类隐层 16、batch=50、lr=5e-3
      （均在论文 Table I 网格范围内，优于默认 J=5/attn=4/hidden=8/batch=20/lr=1e-3）；
    - beta_band=True 可开启论文 §III-B 的 β 频段(12-30Hz)前端（FFT 带通 + 逐窗通道
      标准化）：在 0.1-50Hz 原始宽带信号上模型易受低频慢漂移掩盖（25% 子集约 72%），
      开启 β 频段后同子集 30 轮 val 达 87.2% / test 82.6%。
    """

    def __init__(self, n_classes, seq_len, n_filters=10, attn_dim=8, hidden=16,
                 knn=3, dropout=0.25, beta_band=False):
        super().__init__()
        from scipy.io import loadmat
        locs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "vendor", "locs_orig.mat")
        locs = loadmat(locs_path)["data"]                    # (64, 3)
        dist = np.linalg.norm(locs[:, None] - locs[None], axis=-1)
        A = np.zeros((N_CHANS, N_CHANS))
        for i in range(N_CHANS):
            nn_idx = np.argsort(dist[i])[1:knn + 1]
            A[i, nn_idx] = 1.
        A = np.maximum(A, A.T)                               # 对称
        L = np.diag(A.sum(1)) - A
        _, U = np.linalg.eigh(L)                             # L = UΛU^T
        self.register_buffer("U", torch.from_numpy(U).float())

        self.beta_band = beta_band
        fs = 128
        res = fs / seq_len
        hi_bin = seq_len // 2 + 1
        mask = torch.zeros(hi_bin, dtype=torch.bool)
        p_lo = math.ceil(12 / res)
        p_hi = min(math.ceil(30 / res) + 1, hi_bin)
        mask[p_lo:p_hi] = True
        self.register_buffer("beta_mask", mask)

        self.fc1 = nn.Linear(N_CHANS, attn_dim)
        self.fc2 = nn.Linear(attn_dim, N_CHANS)
        self.theta = nn.Parameter(torch.randn(n_filters, N_CHANS) * 0.1)
        self.fbn = nn.BatchNorm1d(n_filters * N_CHANS)
        self.out1 = nn.Linear(n_filters * N_CHANS, hidden)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.out2 = nn.Linear(hidden, n_classes)

    def forward(self, x):                    # (B, 64, T)
        if self.beta_band:
            T = x.shape[-1]
            spec = torch.fft.rfft(x.float(), n=T, dim=-1)
            spec = spec * self.beta_mask[None, None, :]
            x = torch.fft.irfft(spec, n=T, dim=-1)
            x = x / x.std(dim=-1, keepdim=True).clamp(min=1e-6)
        V = x.transpose(1, 2)                # (B, T, N)
        m = torch.sigmoid(self.fc2(F.relu(self.fc1(V.mean(1)))))
        V = V * m.unsqueeze(1)               # 通道注意力
        X = self.U.T @ V.transpose(1, 2)     # 图傅里叶变换 (B, N, T)
        X = self.U @ (self.theta[:, None, :, None] * X.unsqueeze(0))
        # log 方差池化（时间维）：(J,B,N) -> (B, J*N)
        feat = (X.pow(2).mean(-1) + 1e-8).log().permute(1, 0, 2).flatten(1)
        return self.out2(self.drop(F.relu(self.out1(self.fbn(feat)))))
