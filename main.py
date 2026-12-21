# -*- coding: utf-8 -*-
"""main.py — 批量编排：逐噪声种子 生成数据 -> 跑全部模型。

数据按噪声种子分目录（kul_sn_seed{N}），seed 同时控制 SN 编码/系数抽样
与训练集打乱。已存在的数据集直接复用（每份 ~2.4G），如需重建请手动删除对应目录。

流程（对每个 seed）：
  1. 若 output/kul_sn_seed{N} 不存在 -> make_dataset.py --seed N
  2. bench.py：8 模型 × 4 窗长 × {no, sn}；seed0 轮额外跑 DARNet paired
     结果写入 results/{model}/seed{N}/，每次运行生成新时间戳文件，不跳过已有组

用法：
    python main.py --seeds 0 1 2
    python main.py --seeds 1 --models eegnet faconformer
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "data", "make_dataset.py")
OUT = os.path.join(HERE, "datasets", "output")
WINDOWS = ["5", "3", "2", "1"]
MODELS = ["darnet", "eegnet", "faconformer", "mbssfcc",
          "eeggraphs", "stanet", "mhanet", "s2mformer"]


def sh(cmd):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--windows", nargs="+", default=WINDOWS)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="透传给 bench.py 的额外参数，如 --uid-only / --uid-epochs")
    args = ap.parse_args()

    for seed in args.seeds:
        dset = os.path.join(OUT, f"kul_sn_seed{seed}")
        if not os.path.isdir(dset):
            print(f"\n########## 生成数据集 kul_sn_seed{seed} ##########",
                  flush=True)
            sh([sys.executable, GEN, "--seed", str(seed)])
        else:
            missing = [f"S{i}.npz" for i in range(1, 17)
                       if not os.path.isfile(os.path.join(dset, f"S{i}.npz"))]
            if not os.path.isfile(os.path.join(dset, "manifest.json")):
                missing.append("manifest.json")
            if missing:
                raise RuntimeError(
                    f"数据集目录不完整：{dset}（缺少 {missing[:3]}"
                    f"{' 等' if len(missing) > 3 else ''}）。"
                    f"请手动删除该目录后重跑。")
            print(f"[复用已有数据集] {dset}", flush=True)

        print(f"\n########## 种子 {seed}：基准评测 ##########", flush=True)
        sh([sys.executable, os.path.join(HERE, "bench.py"),
            "--models", *args.models, "--windows", *args.windows,
            "--methods", "no", "sn", "--seeds", str(seed), *args.extra])
        if seed == 0 and not args.extra and "darnet" in args.models:
            # 实验二：paired 一致性训练，仅 DARNet（双卡拆模型时只随 darnet 进程跑一次）
            sh([sys.executable, os.path.join(HERE, "bench.py"),
                "--models", "darnet", "--windows", *args.windows,
                "--methods", "paired", "--seeds", "0"])

    print("\n全部种子完成", flush=True)


if __name__ == "__main__":
    main()
