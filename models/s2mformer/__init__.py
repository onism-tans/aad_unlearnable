# -*- coding: utf-8 -*-
"""models.s2mformer — S²M-Former（NeurIPS 2025, Spiking Symmetric Mixing
Branchformer）官方实现适配包。

- official.py / conv.py：官方仓库 model_zoo 原文件逐行保留
  （AAD_baseline_model/S2M-Former/model_zoo/），仅两处机械修改：
  ① `from dotmap import DotMap` → SimpleNamespace 兜底（仅属性访问，语义不变）；
  ② 删除文件尾部 `__main__` 演示段。
- 依赖 spikingjelly==0.0.0.0.14（新版 0.0.0.0.16+ 移除了 LIFNode 的 backend 参数，
  与官方代码不兼容；服务器需 pip install spikingjelly==0.0.0.0.14）。

协议适配（相对官方 KUL 脚本，均不改变模型结构）：
1. 时间支路输入用原始 64 通道（官方为 CSP-64；本项目已整体移除 CSP，
   与 FAConformer 的处理先例一致）；
2. 频率支路输入 = 5 频段 DE 拓扑图 (B,5,32,32)（data/topo.py 的 de 前端，
   替代官方 data_loader 的 DE 图像管线，插值网格同为 vendor 电极坐标）；
3. 官方逐被试训练 + 0.5 重叠窗 + early stopping(patience=25)；
   本实现按统一协议 pooled、不重叠窗、固定轮数。
"""
from types import SimpleNamespace

import torch
import torch.nn as nn

from spikingjelly.activation_based import surrogate


def _make_args(n_classes, seq_len):
    n_chans = 64
    image_size, patch = 32, 2
    fre_tokens = (image_size // patch) ** 2
    return SimpleNamespace(
        csp_comp=n_chans, in_channels=5, eeg_channel=n_chans,
        embed_dim=8, hidden_dims=16, token_dim=64, channel_dim=32,
        kernel_size=15, num_heads=4, depths=1,
        n_outputs=n_classes, dropout_l=0.0,
        use_norm=True, use_dp=True, use_dw_bias=True, use_rope=False,
        bias=True, patch_size=patch, image_size=image_size,
        ts=4, init_tau=2.0, v_threshold=1.0,
        surrogate_function=surrogate.ATan(alpha=5.0),
        detach_reset=True, backend='torch', spike_mode='lif',
        decay_input=True, scale=True,
        tem_tokens=seq_len, fre_tokens=fre_tokens,
        total_tokens=seq_len + fre_tokens,
        length=seq_len / 128.0, dataset='KULDataset',
    )


class S2MFormerClassifier(nn.Module):
    """官方 SpikingBranchformer 包装：输入 (tem(B,64,T), fre(B,5,32,32))。

    SNN 神经元在两次前向之间必须重置状态；包装层在每次 forward 开头
    调 functional.reset_net（训练与评估都走这里，粒度=batch，与官方
    逐 batch 训练一致）。"""

    def __init__(self, n_classes, seq_len, n_chans=64):
        super().__init__()
        from .official import SpikingBranchformer
        self.core = SpikingBranchformer(_make_args(n_classes, seq_len))

    def forward(self, tem, fre):
        from spikingjelly.activation_based import functional
        functional.reset_net(self.core)
        return self.core(tem, fre)
