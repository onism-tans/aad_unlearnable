# -*- coding: utf-8 -*-
"""models.mhanet — MHANet 官方 PyTorch 实现（AAD_baseline_model/MHANet/model.py）
的单头分类适配版。

结构逐层保留：通道注意力（qkv 1x1 + 深度 3x3 卷积 + 可学温度 + L2 归一化，
内嵌多尺度时间注意力 k∈{2,4,6}）→ 多尺度全局注意力（空洞率 1/2/3，残差）
→ 时空卷积（时间 Conv(1,2)→BN→ELU，空间 Conv(64,1)→BN→ELU，GAP）→ Linear(5→n)。

与官方的三处适配（均不改变前向语义）：
1. 输入统一为 (B, 64, T)（官方 dataloader 给 (B,1,64,T)），内部 unsqueeze；
2. 官方 Multiscale_Temporal_Attention 里硬编码 out.view(32,1,1,-1)（仅 batch=32
   可用），改为按实际 batch  reshape —— 否则最后一个不满 batch 必崩；
3. 官方 (B,1,64,T) 输入约定下首层 permute(0,2,1,3) 在本实现中从 (B,1,64,T)
   开始，逐模块对照官方 forward 顺序（channelAttention→global→spatio-temporal）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from einops import rearrange


class MHANetClassifier(nn.Module):
    """官方 MHANet + 单分类头（n_classes 可配：任务 2 类 / UID 16 类）。"""

    def __init__(self, n_classes, seq_len, n_chans=64):
        super().__init__()
        args = dict(window_length=seq_len, eeg_channel=n_chans)
        self.out = nn.Linear(5, n_classes)

        self.channelAttention = ChannelAttention(args, dim=64, num_heads=16, bias=False)
        self.flatten = nn.Flatten()
        self.Spatiotemporal_Convolution = Spatiotemporal_Convolution(n_chans, seq_len)
        self.Multiscale_Global_Attention = Multiscale_Global_Attention()
        self.gap = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):                    # x (B, 64, T)
        x = x.unsqueeze(1)                   # (B, 1, 64, T) 同官方输入约定
        x = x.permute(0, 2, 1, 3)
        x = self.channelAttention(x)
        x = x.permute(0, 2, 1, 3)
        x = self.Multiscale_Global_Attention(x)
        x = self.Spatiotemporal_Convolution(x)
        x = self.flatten(x)
        return self.out(x)


class Spatiotemporal_Convolution(nn.Module):
    def __init__(self, in_channel, seq_len):
        super().__init__()
        self.Temporal_Convolution = nn.Sequential(
            nn.Conv2d(1, 5, (1, 2), stride=1),
            nn.BatchNorm2d(5),
            nn.ELU())
        self.Spatio_Convolution = nn.Sequential(
            nn.Conv2d(5, 5, (in_channel, 1), stride=1),
            nn.BatchNorm2d(5),
            nn.ELU())
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.Temporal_Convolution(x)
        x = self.Spatio_Convolution(x)
        return self.pool(x)


class ChannelAttention(nn.Module):
    def __init__(self, args, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1,
                                    padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.Multiscale_Temporal_Attention = Multiscale_Temporal_Attention(args)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        v = self.Multiscale_Temporal_Attention(v)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                        head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class Multiscale_Temporal_Layer(nn.Module):
    def __init__(self, seq_len, kernel_size):
        super().__init__()
        self.multiscaleConv = nn.Conv1d(in_channels=1, out_channels=1,
                                        kernel_size=kernel_size, padding='same')
        self.act = nn.ELU()
        self.norm = nn.LayerNorm(seq_len)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.multiscaleConv(x)
        x = self.norm(x)
        x = self.act(x)
        return self.pool(x)


class Multiscale_Temporal_Attention(nn.Module):
    def __init__(self, args):
        super().__init__()
        seq_len = args["window_length"]
        self.spatioConv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(64, 1))
        self.upChannelConv = nn.Conv1d(in_channels=1, out_channels=3, kernel_size=1,
                                       stride=1, padding=0)
        self.project_out = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=1,
                                     stride=1)
        self.multiTemporal_K_2 = Multiscale_Temporal_Layer(seq_len, kernel_size=2)
        self.multiTemporal_K_4 = Multiscale_Temporal_Layer(seq_len, kernel_size=4)
        self.multiTemporal_K_6 = Multiscale_Temporal_Layer(seq_len, kernel_size=6)

    def forward(self, x):
        b = x.shape[0]
        x = x.permute(0, 2, 1, 3)
        x = self.spatioConv(x)
        x = self.upChannelConv(x.squeeze(2))
        x, y, z = x.chunk(3, dim=1)
        x_attn = self.multiTemporal_K_2(x)
        y_attn = self.multiTemporal_K_4(y)
        z_attn = self.multiTemporal_K_6(z)
        out = x_attn * x + y_attn * y + z_attn * z
        # 官方此处硬编码 view(32,1,1,-1)（batch=32 专属），按实际 batch 适配
        out = out.view(b, 1, 1, -1)
        return self.project_out(out)


class Multiscale_Global_Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.downchannel = nn.Conv2d(3, 1, 1, 1, 0)
        self.norm = nn.BatchNorm2d(1)
        self.dilation_rate = 3
        self.conv_0 = nn.Conv2d(1, 1, 3, padding='same', dilation=1)
        self.conv_1 = nn.Conv2d(1, 1, 5, padding='same', dilation=2)
        self.conv_2 = nn.Conv2d(1, 1, 7, padding='same', dilation=self.dilation_rate)
        self.upChannel = nn.Sequential(nn.Conv2d(1, 3, 1, 1, 0))

    def forward(self, x):
        shortcut = x.clone()
        x = self.norm(x)
        x = self.upChannel(x)
        y = x.clone()
        y1, y2, y3 = torch.chunk(y, 3, dim=1)
        attn_0 = self.conv_0(y1) * y1
        attn_1 = self.conv_1(y2) * y2
        attn_2 = self.conv_2(y3) * y3
        attn = torch.cat([attn_0, attn_1, attn_2], dim=1)
        out = x * attn
        return self.downchannel(out) + shortcut
