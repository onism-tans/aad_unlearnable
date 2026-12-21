# -*- coding: utf-8 -*-
"""从 KUL_raw 生成按时间切分的干净对照与 SN 加噪数据。
整 trial 0.1-50Hz 带通 + 50Hz 陷波 filtfilt 后末尾截断 360s；输出目录以噪声种子命名。
SN 方波参数沿用 luyun/preprocess_kul_sn.py：10 bit × 8 样本/位（周期 80 样本）。"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch

import os
RAW_DEFAULT = os.environ.get("KUL_RAW_DIR", r"D:\DataSets\KUL_raw\eeg")


N_SUBJECTS = 16
N_TRIALS = 8
N_CHANNELS = 64
FS = 128
TRIAL_SAMPLES = 46_080
SEGMENTS = {
    "train": (0, 37_324),
    "val": (37_324, 41_472),
    "test": (41_472, TRIAL_SAMPLES),
}
BAND_HZ = (0.1, 50)
FILTER_ORDER = 4
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
AMPLITUDE = 0.5
BITS = 10
SAMPLES_PER_BIT = 8    # luyun 口径：10 bit × 8 样本/位（周期 80 样本）


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _first(v):
    """解包 mat 里的嵌套 object 数组到标量。"""
    a = np.asarray(v)
    while a.size == 1 and a.dtype == object:
        a = np.asarray(a.ravel()[0])
    return a.ravel()[0]


def load_segments(path, b, a, b_notch, a_notch):
    """KUL_raw：整 trial 带通 + 50Hz 陷波 filtfilt 后截断 46080，按样本点切三段（不做 z-score）。"""
    trials = loadmat(path, variable_names=["trials"])["trials"]
    splits = {
        name: np.empty((N_TRIALS, N_CHANNELS, stop - start), dtype=np.float32)
        for name, (start, stop) in SEGMENTS.items()
    }
    trial_ids, labels = [], []
    for index in range(trials.shape[1]):
        trc = trials[0, index]
        raw = trc["RawData"]
        while isinstance(raw, np.ndarray) and raw.size == 1 and raw.dtype == object:
            raw = raw.ravel()[0]
        eeg = raw["EegData"]
        while isinstance(eeg, np.ndarray) and eeg.size == 1 and eeg.dtype == object:
            eeg = eeg.ravel()[0]
        eeg = np.asarray(eeg, dtype=np.float64)              # (样本, 64)
        label = str(_first(trc["attended_ear"]))
        if eeg.ndim != 2 or eeg.shape[1] != N_CHANNELS or label not in ("L", "R"):
            continue
        if eeg.shape[0] < TRIAL_SAMPLES:
            raise ValueError(f"{path.name} trial {index + 1} 长度不足：{eeg.shape[0]}")
        sig = filtfilt(b, a, eeg.T, axis=-1)                 # 整 trial 带通 (64, T)
        sig = filtfilt(b_notch, a_notch, sig, axis=-1)       # 整 trial 50Hz 陷波
        sig = sig[:, :TRIAL_SAMPLES]                         # 末尾截断到 360s
        for name, (start, stop) in SEGMENTS.items():
            splits[name][len(labels)] = sig[:, start:stop]
        trial_ids.append(index + 1)
        labels.append(0 if label == "L" else 1)
        if len(labels) == N_TRIALS:
            break
    if len(labels) != N_TRIALS or set(labels) != {0, 1}:
        raise ValueError(f"{path.name} 的有效试次数或标签不符合实验要求。")
    if not all(np.isfinite(x).all() for x in splits.values()):
        raise ValueError(f"{path.name} 滤波后出现 NaN 或 Inf。")
    return splits, np.array(labels, dtype=np.int64), np.array(trial_ids, dtype=np.int64)


def make_template(code, channel_coefficients, x_train, amplitude=AMPLITUDE):
    bits = np.array([int(bit) for bit in f"{code:0{BITS}b}"], dtype=np.float64)
    period = np.repeat(bits * 2 - 1, SAMPLES_PER_BIT)
    waveform = np.resize(period, x_train.shape[-1])
    sigma = float(x_train.std(dtype=np.float64))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("训练段的标准差必须为有限正数。")
    template = (amplitude * sigma * channel_coefficients[:, None] * waveform).astype(np.float32)
    return template, sigma


def generate(raw_dir, output, seed=0, amplitude=AMPLITUDE):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"输出目录已有文件，如需重新生成请先手动删除：{output}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"原始数据目录不存在：{raw_dir}\n"
            f"请设置环境变量 KUL_RAW_DIR（如 export KUL_RAW_DIR=/data/KUL_raw/eeg），"
            f"或传入 --raw-dir 指向 S1.mat~S16.mat 所在目录。")
    source_paths = [raw_dir / f"S{i}.mat" for i in range(1, N_SUBJECTS + 1)]
    for source in source_paths:
        if not source.is_file():
            raise FileNotFoundError(source)
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    codes = rng.choice(np.arange(1, 1000), size=N_SUBJECTS, replace=False)
    coefficients = rng.uniform(0.5, 1.5, size=(N_SUBJECTS, N_CHANNELS))
    b, a = butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=FS)
    b_notch, a_notch = iirnotch(NOTCH_HZ, NOTCH_Q, fs=FS)
    manifest = {
        "dataset": output.name,
        "source": "KUL_raw (D:/DataSets/KUL_raw/eeg), 128 Hz",
        "sample_rate_hz": FS,
        "trial_samples": TRIAL_SAMPLES,
        "trial_selection": "first 8 trials with 64 channels and an L/R label; 整 trial 滤波后末尾截断到 360s",
        "source_trial_index_base": 1,
        "segments_samples_zero_based_half_open": SEGMENTS,
        "filter": {
            "design": "scipy.signal.butter",
            "application": "scipy.signal.filtfilt on the whole trial, then truncate to 46080 samples and split (无段边界瞬态)",
            "order": FILTER_ORDER,
            "band_hz": BAND_HZ,
            "numerator": b.tolist(),
            "denominator": a.tolist(),
            "notch_50hz": {
                "design": "scipy.signal.iirnotch",
                "f0_hz": NOTCH_HZ,
                "Q": NOTCH_Q,
                "application": "scipy.signal.filtfilt on the whole trial after 0.1-50Hz bandpass",
                "numerator": b_notch.tolist(),
                "denominator": a_notch.tolist(),
            },
        },
        "noise": {
            "method": "SN",
            "seed": seed,
            "rng": type(rng.bit_generator).__name__,
            "amplitude": amplitude,
            "bits": BITS,
            "samples_per_bit": SAMPLES_PER_BIT,
            "code_range_inclusive": [1, 999],
            "channel_coefficient_range": [0.5, 1.5],
            "sigma": "population standard deviation of all clean filtered training values per subject",
            "template_alignment": "same subject template starts at sample zero of each training segment",
        },
        "arrays": {
            "x_train_clean": "float32 [trial, channel, time]; clean filtered training segments",
            "x_train_sn": "float32 [trial, channel, time]; clean training segments plus subject SN",
            "x_val": "float32 [trial, channel, time]; shared clean validation segments",
            "x_test": "float32 [trial, channel, time]; shared clean test segments",
            "y": "int64 [trial]; 0=left, 1=right",
            "trial_ids": "int64 [trial]; 1-based positions in source MAT file",
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "generator_sha256": sha256(Path(__file__)),
        "subjects": [],
    }
    with TemporaryDirectory(prefix=".generate-", dir=output) as directory:
        staging = Path(directory)
        for index, source in enumerate(source_paths):
            splits, y, trial_ids = load_segments(source, b, a, b_notch, a_notch)
            clean = splits["train"]
            template, sigma = make_template(
                codes[index], coefficients[index], clean, amplitude=amplitude)
            x_train_sn = clean + template
            name = f"S{index + 1}.npz"
            np.savez_compressed(staging / name, x_train_clean=clean, x_train_sn=x_train_sn,
                                x_val=splits["val"], x_test=splits["test"], y=y,
                                trial_ids=trial_ids)
            manifest["subjects"].append({
                "id": index + 1,
                "source_file": source.name,
                "source_sha256": sha256(source),
                "output_file": name,
                "output_sha256": sha256(staging / name),
                "trial_ids": trial_ids.tolist(),
                "label_counts": np.bincount(y, minlength=2).tolist(),
                "sn_code": int(codes[index]),
                "channel_coefficients": coefficients[index].tolist(),
                "train_sigma": sigma,
                "template_rms": float(np.sqrt(np.mean(template ** 2, dtype=np.float64))),
                "template_linf": float(np.max(np.abs(template))),
            })
            print(f"S{index + 1:02d}/{N_SUBJECTS}: {name}, "
                  f"train={clean.shape}, 0/1={np.bincount(y, minlength=2).tolist()}", flush=True)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        for subject in manifest["subjects"]:
            name = subject["output_file"]
            (staging / name).rename(output / name)
        (staging / "manifest.json").rename(output / "manifest.json")
    print(f"已生成 {N_SUBJECTS} 份被试数据：{output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path(RAW_DEFAULT))
    parser.add_argument("--seed", type=int, default=0,
                        help="随机种子：控制 SN 编码/通道系数抽样，输出目录自动按种子命名（默认 0）")
    parser.add_argument("--amplitude", type=float, default=AMPLITUDE,
                        help="SN 幅度系数 k（默认 0.5，论文主设定；非默认值时输出目录自动带 _a{k} 后缀）")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="自定义输出目录（用于暂存生成，避免与正在读取的数据目录冲突）")
    args = parser.parse_args()
    tag = "" if args.amplitude == AMPLITUDE else f"_a{args.amplitude:g}"
    out = args.out_dir or (Path(__file__).resolve().parent.parent / "datasets" / "output"
                           / f"kul_sn{tag}_seed{args.seed}")
    generate(args.raw_dir, out, seed=args.seed, amplitude=args.amplitude)


if __name__ == "__main__":
    main()
