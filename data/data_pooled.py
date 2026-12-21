# -*- coding: utf-8 -*-
"""data_pooled.py — 加载 kul_sn_seed0 数据集（连续段格式）并切窗 pooled。

数据集：datasets/output/kul_sn_seed{N}/S{1..16}.npz
    x_train_clean / x_train_sn (8, 64, 37324)   训练段（干净 / SN 加噪）
    x_val (8, 64, 4148) / x_test (8, 64, 4608)  共享干净验证/测试段
    y (8,) 任务标签；trial_ids (8,)

加载时按不重叠窗切分（窗长 = window_s 秒）；method:
    no -> x_train_clean，sn -> x_train_sn（val/test 恒定干净）。
16 被试拼接后训练集按种子打乱。paired 条件下 no/sn 的窗逐一对齐。
"""
import glob
import os

import numpy as np

NPZ_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "datasets", "output"))
FS = 128
DATASET_DIR_OVERRIDE = None


def npz_dir(seed):
    """默认按噪声种子分目录：kul_sn_seed{N}；--dataset-dir 可指定自定义目录。"""
    if DATASET_DIR_OVERRIDE:
        return DATASET_DIR_OVERRIDE
    return os.path.join(NPZ_ROOT, f"kul_sn_seed{seed}")


def cache_tag():
    """自定义数据集目录时给缓存键加目录名后缀，避免与默认数据串缓存。"""
    if DATASET_DIR_OVERRIDE:
        return "_" + os.path.basename(os.path.normpath(DATASET_DIR_OVERRIDE))
    return ""

# 兼容旧接口：频段固定 0.1-50Hz，无变体标记
BAND_TAG = os.environ.get("KUL_BAND_TAG", "")


def _window(sig, win):
    """sig (n_trials, 64, T) -> (N, 64, win) 不重叠切窗。"""
    n = sig.shape[-1] // win
    return np.stack([sig[:, :, i * win:(i + 1) * win]
                     for i in range(n)], axis=1).reshape(-1, sig.shape[1], win)


def load_pooled(window_s, method, seed):
    """返回 tr/va/te 各 (x, y, s)：x (N,64,win) float32，y 任务，s 被试。"""
    field = {"no": "x_train_clean", "sn": "x_train_sn"}.get(method)
    if field is None:
        raise ValueError(f"只支持条件 no / sn，收到: {method}")
    dset = npz_dir(seed)
    files = sorted(glob.glob(os.path.join(dset, "S*.npz")))
    if len(files) != 16:
        raise FileNotFoundError(
            f"数据集不完整: {dset}（{len(files)}/16）\n"
            f"请先运行: python data/make_dataset.py --seed {seed}")
    win = int(window_s * FS)
    tr = {"x": [], "y": [], "s": []}
    va = {"x": [], "y": [], "s": []}
    te = {"x": [], "y": [], "s": []}
    for k, f in enumerate(files):
        d = np.load(f)
        for split, dst, fld in (("tr", tr, field), ("va", va, "x_val"),
                                ("te", te, "x_test")):
            sig = d[fld]                              # (8, 64, T)
            n = sig.shape[-1] // win
            dst["x"].append(_window(sig, win))
            dst["y"].append(np.repeat(d["y"], n))
            dst["s"].append(np.full(8 * n, k, np.int64))
    out = []
    for dst in (tr, va, te):
        out.append((np.concatenate(dst["x"]).astype(np.float32),
                    np.concatenate(dst["y"]),
                    np.concatenate(dst["s"])))
    (x_tr, y_tr, s_tr), va_t, te_t = out
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(y_tr))
    return (x_tr[perm], y_tr[perm], s_tr[perm]), va_t, te_t
