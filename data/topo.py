# -*- coding: utf-8 -*-
"""topo.py — 窗信号 -> 频段功率头皮拓扑图（MBSSFCC 的输入特征）。

1. 对每窗做 FFT，取 5 个频段的 log2 功率和（每通道一个值）；
2. 64 电极 3D 坐标（vendor/locs_orig.mat）-> 方位等距投影 2D -> griddata 插值成 32x32 图；
3. 标准化 + NaN 置零。结果按 (数据集, split, 频段组合) 缓存到 cache/topo/。
"""
import math
import os

import numpy as np
from scipy.interpolate import griddata
from scipy.io import loadmat
from sklearn.preprocessing import scale

import config as C

LOCS_MAT = os.path.join(C.ROOT, "vendor", "locs_orig.mat")
IMG_SIZE = 32
FS = 128
BANDS = [(1, 3), (4, 7), (8, 13), (14, 30), (31, 50)]  # delta..gamma

_grid = None


def _grid_points():
    global _grid
    if _grid is None:
        def cart2sph(x, y, z):
            r = math.sqrt(x * x + y * y + z * z)
            elev = math.asin(z / r) if r else 0.
            az = math.atan2(y, x)
            return r, az, elev

        locs_3d = loadmat(LOCS_MAT)["data"]
        locs_2d = []
        for pos in locs_3d:
            r, az, elev = cart2sph(pos[0], pos[1], pos[2])
            # pol2cart(az, pi/2 - elev)
            rho = math.pi / 2 - elev
            locs_2d.append([rho * math.cos(az), rho * math.sin(az)])
        locs_2d = np.array(locs_2d)
        gx, gy = np.mgrid[
            locs_2d[:, 0].min():locs_2d[:, 0].max():IMG_SIZE * 1j,
            locs_2d[:, 1].min():locs_2d[:, 1].max():IMG_SIZE * 1j]
        _grid = (locs_2d, gx, gy)
    return _grid


def band_power(x, band):
    """x (N, 64, T) -> (N, 64) 频段功率。"""
    lo, hi = band
    T = x.shape[-1]
    res = FS / T
    p_lo = math.ceil(lo / res)
    p_hi = math.ceil(hi / res) + 1
    fft = np.abs(np.fft.fft(x, n=T, axis=-1)) / T
    return np.sum(fft[:, :, p_lo:p_hi] ** 2, axis=-1)


def band_power_log(x, band):
    """MBSSFCC 口径：log2(Σ|FFT|^2 / T)（其 'DE' 的近似）。"""
    lo, hi = band
    T = x.shape[-1]
    res = FS / T
    p_lo = math.ceil(lo / res)
    p_hi = math.ceil(hi / res) + 1
    fft = np.abs(np.fft.fft(x, n=T, axis=-1))
    power = np.sum(fft[:, :, p_lo:p_hi] ** 2, axis=-1)
    return np.log2(power / T + 1e-12)


def band_power_de(x, band):
    """S²M-Former 频率支路口径：微分熵 DE = 0.5·ln(2πe·σ²_band)，
    σ²_band 用该频段平均功率近似（每窗每通道每频段一个标量）。"""
    lo, hi = band
    T = x.shape[-1]
    res = FS / T
    p_lo = math.ceil(lo / res)
    p_hi = math.ceil(hi / res) + 1
    fft = np.abs(np.fft.fft(x, n=T, axis=-1))
    power = np.sum(fft[:, :, p_lo:p_hi] ** 2, axis=-1)
    var = power / max(p_hi - p_lo, 1)
    return 0.5 * np.log(2 * math.pi * math.e * var + 1e-12)


def to_images(x, band, kind="power"):
    """x (N, 64, T) -> (N, 32, 32) 拓扑图。kind: power / log / de。"""
    locs_2d, gx, gy = _grid_points()
    if kind == "power":
        feat = band_power(x, band)
    elif kind == "de":
        feat = band_power_de(x, band)
    else:
        feat = band_power_log(x, band)
    imgs = np.stack([griddata(locs_2d, feat[i], (gx, gy),
                              method="cubic", fill_value=np.nan)
                     for i in range(len(feat))])
    imgs[~np.isnan(imgs)] = scale(imgs[~np.isnan(imgs)])
    return np.nan_to_num(imgs).astype(np.float32)


def load_topo_cached(window_s, method, band_idx_list, seed, kind="power"):
    """返回 train/val/test 的拓扑图，形状 (N, len(band_idx_list), 32, 32)。
    依赖 data_pooled.load_pooled 的切分（相同种子），逐 split 缓存。"""
    from data.data_pooled import load_pooled, BAND_TAG, cache_tag
    cache_dir = os.path.join(C.ROOT, "cache", "topo")
    os.makedirs(cache_dir, exist_ok=True)
    key = (f"kul_{window_s:g}s_{method}"
           + (f"_{BAND_TAG}" if BAND_TAG else "")
           + f"_b{'-'.join(map(str, band_idx_list))}_{kind}_seed{seed}"
           + cache_tag())
    path = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["tr"], d["va"], d["te"]
    splits = load_pooled(window_s, method, seed)
    outs = []
    for x, _, _ in splits:
        imgs = np.stack([to_images(x, BANDS[b], kind) for b in band_idx_list],
                        axis=1)                      # (N, B, 32, 32)
        outs.append(imgs)
    np.savez(path, tr=outs[0], va=outs[1], te=outs[2])
    return outs[0], outs[1], outs[2]
