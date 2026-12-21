# -*- coding: utf-8 -*-
"""config.py — 评测基准全局超参。"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")

DATASETS = {
    "kul": dict(n_subj=16, n_trials=8, fs=128, n_chans=64),
}

WINDOWS = [5.0, 3.0, 2.0, 1.0]
METHODS = ["no", "sn"]

SEED = 0
UID_MAX_EPOCH = 50     # UID 攻击器默认最多训练轮数；任务模型仍按 MODEL_HP

# 7 个基准模型的训练超参（UID 攻击器跟随任务侧优化器/lr/batch/调度器）。
# 固定轮数训练：任务 best-val 选轮、UID 取末轮（默认最多 UID_MAX_EPOCH=50 轮）。
#   sched: None | "keras_decay"(MBSSFCC: lr/(1+decay*step))
#          | "chen_decay"(EEGNet: x0.1@ep50, x0.01@ep100)
#          | "cosine"(SWCNN: CosineAnnealingLR, T_max=实际训练轮数, eta_min 可选)
MODEL_HP = {
    # DARNet：Adam 5e-4 / wd 3e-4 / batch 32 / 任务 100 轮（best-val 选轮）
    "darnet":     dict(opt="adam",    lr=5e-4, wd=3e-4,  batch=32, epochs=100, sched=None),
    # EEGNet：Lawhern et al. 标准容量 F1=8/F2=16；lr=1e-3 / batch=64 + 第 50 轮降学习率
    "eegnet":     dict(opt="adam",    lr=1e-3, wd=5e-4,  batch=64, epochs=100, sched="chen_decay"),
    # MBSSFCC：RMSprop 3e-4 + Keras 逐步衰减(decay=3e-4) / batch 32 / 任务 50 轮
    "mbssfcc":    dict(opt="rmsprop", lr=3e-4, wd=0.0,   batch=32, epochs=50, sched="keras_decay", decay=3e-4),
    # FAConformer：Adam 5e-4 / wd 3e-4 / batch 32 / 100 轮，主 CE + 1.0×8 分支辅助 CE
    "faconformer": dict(opt="adam",   lr=5e-4, wd=3e-4,  batch=32, epochs=100, sched=None),
    # CosineLR：后期 val 抖动明显（相邻 epoch ±3~5 点），末期降 lr 收敛更稳
    # STAnet：Adam lr=1e-3、任务 300 轮、batch=64、无显式 wd、无调度器（官方口径）；UID 50 轮
    "stanet":     dict(opt="adam",    lr=1e-3, wd=0.0,   batch=64, epochs=200, sched=None, uid_epochs=50),
    # EEG-Graph Net：lr=1e-3；J=10/attn8/hidden16/batch50 为原论文 Table I 网格内 pooled 调优
    "eeggraphs":  dict(opt="adam",    lr=1e-3, wd=0.0,   batch=50, epochs=200, sched=None),
    # MHANet：AdamW 5e-3 / wd 3e-4 / batch 32 / 100ep + CosineWR(T0=10, T_mult=2)
    "mhanet":     dict(opt="adamw",   lr=5e-3, wd=3e-4,  batch=32, epochs=100, sched="cosine_wr_10"),
    # S²M-Former（NeurIPS 2025 SNN）：Adam 2e-4 / wd 1e-2 + CosineWR(T0=30, T_mult=3)；
    # batch=8（注意力内存∝batch×tokens²，5s 窗 batch 32 在 12G 卡 OOM）
    "s2mformer":  dict(opt="adam",    lr=2e-4, wd=1e-2,  batch=8, epochs=50, sched="cosine_wr_s2m", uid_epochs=30),
}
