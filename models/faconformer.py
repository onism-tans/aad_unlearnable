# -*- coding: utf-8 -*-
"""models.faconformer — 官方 FAConformer 骨干（逐层保留）+ 单头/辅助头包装。

官方仓库：AAD_baseline_model/FAConformer/models/FAConformer.py。
输入为原始 64 通道，按 8 个子带做 FFT 带通滤波得到 (B, 8, 64, T)。此处将 8 子带滤波放入 forward
（rfft 实权重 + irfft，与官方 filter_signal_by_fft 逐点数值误差 < 3e-7），避免
缓存 8 倍体积的中间张量。训练损失 = 主分类 CE + λ(=1.0) × 8 个分支 CE 的均值。
注：官方 filter_signal_by_fft 的负频率掩码为 [N-(p_hi-p_lo) : N-p_lo]，自第 2 个
子带起上下界颠倒（空切片），ifft 取实部后幅度为标准双边带通的 0.5 倍（第 1 子带
与奈奎斯特频点另含部分对称权重）；这里用 0.5*(M[k]+M[(N-k)%N]) 精确复现该行为。
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange

KUL_BANDS_8 = [(1, 4), (4, 8), (8, 10), (10, 13),
               (13, 20), (20, 30), (30, 50), (50, 64)]
FS = 128
AUX_LAMBDA = 1.0


class Conv(nn.Module):
    def __init__(self, conv, activation=None, bn=None):
        nn.Module.__init__(self)
        self.conv = conv
        self.activation = activation
        if bn:
            self.conv.bias = None
        self.bn = bn

    def forward(self, x):
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x


class LogPowerLayer(nn.Module):
    def __init__(self, dim):
        super(LogPowerLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.log(torch.clamp(torch.mean(x ** 2, dim=self.dim), 1e-4, 1e4))


class InterFre(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)

    def forward(self, x):
        out = sum(x)
        out = F.gelu(out)
        return out


class Stem(nn.Module):
    def __init__(self, data_name, in_planes, out_planes=64, kernel_size=63,
                 patch_size=125, radix=2):
        nn.Module.__init__(self)
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.mid_planes = out_planes * radix
        self.kernel_size = kernel_size
        self.radix = radix
        self.patch_size = patch_size
        self.data_name = data_name

        self.sconv = Conv(nn.Conv1d(self.in_planes, self.mid_planes, 1,
                                    bias=False, groups=radix),
                          bn=nn.BatchNorm1d(self.mid_planes), activation=None)
        self.tconv = nn.ModuleList()
        for _ in range(self.radix):
            self.tconv.append(Conv(
                nn.Conv1d(self.out_planes, self.out_planes, kernel_size, 1,
                          groups=self.out_planes, padding=kernel_size // 2,
                          bias=False),
                bn=nn.BatchNorm1d(self.out_planes), activation=None))
            kernel_size //= 2
        self.interFre = InterFre()
        self.power = LogPowerLayer(dim=3)
        self.dp = nn.Dropout(0.5)

    def forward(self, x):
        N, C, T = x.shape
        out = self.sconv(x)
        out = torch.split(out, self.out_planes, dim=1)
        out = [m(x) for x, m in zip(out, self.tconv)]
        out = self.interFre(out)
        out = out.reshape(N, self.out_planes, T // self.patch_size,
                          self.patch_size)
        out = self.power(out)
        return self.dp(out)


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d",
                            h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d",
                           h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=2, drop_p=0.5,
                 forward_expansion=4, forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion,
                                 drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            ))
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size, num_heads):
        super().__init__(*[TransformerEncoderBlock(emb_size, num_heads)
                           for _ in range(depth)])


class LinearWithConstraint(nn.Linear):
    def __init__(self, *args, doWeightNorm=True, max_norm=0.5, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super(LinearWithConstraint, self).forward(x)


class TransformerResize(nn.Module):
    def __init__(self, input_dim, output_dim, num_heads, num_layers,
                 dim_feedforward, dropout=0.1):
        super(TransformerResize, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = x.permute(2, 0, 1)
        x = self.transformer_encoder(x)
        x = self.fc(x)
        x = x.permute(1, 0, 2)
        out = x.flatten(1)
        return x, out


class FAConformer(nn.Module):
    def __init__(self, data_name, in_planes, out_planes_branch,
                 out_planes_total, kernel_size, radix, patch_size,
                 time_points, num_classes, depth_branch, num_heads_branch,
                 depth_total, num_heads_total, num_bands, dim_feedforward):
        nn.Module.__init__(self)
        self.in_planes = in_planes * radix
        self.out_planes_branch = out_planes_branch
        self.out_planes_total = out_planes_total
        self.emb_size = time_points // patch_size
        n_b = 8
        self.stems = nn.ModuleList([
            Stem(data_name, self.in_planes, out_planes_branch, kernel_size,
                 patch_size=patch_size, radix=radix) for _ in range(n_b)])
        self.trans = nn.ModuleList([
            TransformerEncoder(depth_branch, self.emb_size, num_heads_branch)
            for _ in range(n_b)])
        self.TransformerResize = TransformerResize(
            input_dim=out_planes_branch * self.emb_size,
            output_dim=out_planes_total, num_heads=num_heads_total,
            num_layers=depth_total, dim_feedforward=dim_feedforward,
            dropout=0.1)
        self.fc = LinearWithConstraint(out_planes_total * num_bands,
                                       num_classes, doWeightNorm=True)
        self.fc_branches = nn.ModuleList([
            LinearWithConstraint(out_planes_branch * self.emb_size,
                                 num_classes, doWeightNorm=True)
            for _ in range(n_b)])

    def forward(self, x):
        feats = [self.trans[i](self.stems[i](x[:, i]))
                 for i in range(8)]
        flat = [f.flatten(1) for f in feats]
        cat = torch.stack(flat, dim=2)
        _, out = self.TransformerResize(cat)
        main = self.fc(out)
        branches = [self.fc_branches[i](flat[i]) for i in range(8)]
        return (main, *branches)


class FAConformerClassifier(nn.Module):
    """输入 (B,64,T) 原始 64 通道，内部做官方 8 子带滤波。
    forward 返回主分类 logits；forward_with_aux 额外返回 8 个分支 logits。"""

    def __init__(self, n_classes, seq_len, n_chans=64):
        super().__init__()
        self.net = FAConformer(
            data_name="KUL", in_planes=n_chans, out_planes_branch=64,
            out_planes_total=32, kernel_size=63, radix=1, patch_size=32,
            time_points=seq_len, num_classes=n_classes, depth_branch=2,
            num_heads_branch=2, depth_total=2, num_heads_total=2,
            num_bands=8, dim_feedforward=16)
        self.register_buffer("band_weights", self._make_band_weights(seq_len))

    @staticmethod
    def _make_band_weights(T):
        res = FS / T
        weights = torch.zeros(len(KUL_BANDS_8), T // 2 + 1)
        for i, (lo, hi) in enumerate(KUL_BANDS_8):
            p_lo = math.ceil(lo / res)
            p_hi = math.ceil(hi / res) + 1
            full = np.zeros(T)
            full[p_lo:p_hi] = 1.0
            full[T - (p_hi - p_lo):T - p_lo] = 1.0
            w = 0.5 * (full + np.roll(full[::-1], 1))
            w[0] = full[0]
            w[T // 2] = full[T // 2]
            weights[i] = torch.from_numpy(w[:T // 2 + 1])
        return weights

    def _split_bands(self, x):
        T = x.shape[-1]
        spec = torch.fft.rfft(x.float(), n=T, dim=-1)
        band_spec = spec.unsqueeze(1) * self.band_weights[None, :, None, :]
        return torch.fft.irfft(band_spec, n=T, dim=-1)

    def forward_with_aux(self, x):
        if x.dim() == 3:
            x = self._split_bands(x)
        outs = self.net(x)
        return outs[0], list(outs[1:])

    def forward(self, x):
        if x.dim() == 3:
            x = self._split_bands(x)
        return self.net(x)[0]
