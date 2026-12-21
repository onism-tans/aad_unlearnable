# aad_unlearnable — KUL-AAD 用户身份隐私保护基准评测

在 SN 用户级扰动数据集上，对 6 个代表性 AAD 基线模型做"任务 + UID"双任务评测
（代码中另附 MHANet、S²M-Former 实验性实现）：
任务 = 左右听觉注意二分类（`test_task_acc`，越高越好）；UID = 16 类被试识别
（`test_uid_acc`，随机 6.25%，越低 = 隐私越好）。创新点实验：DARNet paired
配对一致性训练（PCT）——发布方同时持有干净/扰动信号时，以 32 维中间特征的
余弦对齐正则恢复 SN 造成的任务损失。

`results/checkpoints/` 提供了 4 个轻量示例权重（DARNet PCT / UID 与 EEGNet
SN 任务 / UID，2 s 窗 seed 0，合计约 1.2 MB），详见该目录下的说明。

## 目录结构

```
aad_unlearnable/
├── main.py            # ★ 唯一主运行脚本：逐种子 生成数据(缺失时) → 全模型基准
├── bench.py           # 评测引擎（训练/评测实现；也可直接 CLI 跑单组/消融）
├── config.py          # 全局常数 + MODEL_HP 超参表
├── data/              # 数据流水线
│   ├── make_dataset.py  # KUL_raw → datasets/output/kul_sn_seed{N}/（见下"数据口径"）
│   ├── data_pooled.py   # npz 加载、pooled 切窗（不重叠窗；--dataset-dir 可覆盖）
│   └── topo.py          # 5 频段 log 功率 32×32 头皮拓扑图（MBSSFCC 输入特征）
├── models/            # 6 个基准模型：darnet / eegnet / faconformer / mbssfcc /
│                      # stanet / eeggraphs（另含 mhanet / s2mformer 实验实现）
├── vendor/            # locs_orig.mat（64 电极 3D 坐标，BioSemi-64 蒙太奇）
├── datasets/output/   # 【生成物，gitignore】kul_sn_seed{N}/ 各 16 个 npz + manifest
├── cache/             # 【生成物，gitignore】topo 特征缓存（按 窗长×条件×种子 分文件）
└── results/           # 【默认 gitignore】bench_*.json/.log + models/*.pt + 汇总 csv
    └── checkpoints/   # 【随仓库开源】4 个轻量示例权重（DARNet / EEGNet，2 s 窗）
```

## 快速开始

```bash
pip install torch numpy scipy scikit-learn mne matplotlib einops spikingjelly==0.0.0.0.14
export KUL_RAW_DIR=/path/to/KUL_raw/eeg        # 原始 KUL 数据（S1..S16.mat）
python data/make_dataset.py --seed 0           # 生成数据集（~2.4G/份，种子 0/1/2 各一份；
                                               # 非默认幅度加 --amplitude 1.0 → kul_sn_a1_seed0/）
python main.py --seeds 0 1 2                   # 全量：8 模型 × 4 窗 × {no,sn}（缺失数据自动补生成）
python main.py --seeds 0                       # seed0 自动附带 DARNet paired ×4 窗
```

单组实验 / 消融（直接用 bench.py）：

```bash
python bench.py --models darnet --windows 5 3 2 1 --methods no sn --seeds 0
python bench.py --methods paired --models darnet --windows 5 3 2 1 --seeds 0   # PCT
python bench.py --uid-only --models eegnet --windows 2 --methods sn --seeds 0 \
       --uid-epochs 300                          # UID 轮数上限（默认 50）
python data/make_dataset.py --seed 0 --amplitude 1.0   # 幅度消融数据（kul_sn_a1_seed0/）
```

## 数据口径（`data/make_dataset.py`）

**输入**：KUL 原始数据 `KUL_raw/eeg/S{1..16}.mat`（16 被试，128 Hz，64 通道，
左右听觉注意范式），路径用环境变量 `KUL_RAW_DIR` 指定。

**生成步骤**（每被试独立执行，16 个 npz + 1 份 manifest）：

1. **trial 选择**：取每被试前 8 个有效 trial（各含 L/R 标签，4/4 平衡）；
2. **整 trial 零相位滤波**：0.1–50 Hz Butterworth 4 阶带通（`filtfilt`）
   + 50 Hz 工频陷波（`iirnotch`，Q=30）；
3. **截断**：取末尾 46080 样本（= 360 s @128 Hz）；
4. **信号级时序硬切**（不滑窗、无重叠、无 trial 间混拼）：
   train `0:37324` / val `37324:41472` / test `41472:46080`（81% / 9% / 10%）；
5. **SN 用户级扰动，只加在训练段**：
   `x_sn = x_clean + k · σ_u · c_u · template_u`，其中
   - `σ_u` = 该用户**干净滤波后训练段全部数值的总体标准差**；
   - `c_u` = 逐通道系数，独立采样 `~ U(0.5, 1.5)`；
   - `template_u` = 10-bit 方波（每 bit 8 样本 → 周期 80 样本 ≈ 0.625 s），
     码值取自 1–999 **无放回**（每用户唯一），模板从训练段样本 0 对齐开始；
   - `k` = 幅度系数，**默认 0.5（论文主设定）**，`--amplitude` 可调
     （非默认值输出目录自动带 `_a{k}` 后缀，如 `kul_sn_a1_seed0/`）；
6. **不做任何归一化**（无 z-score——幅度指纹是隐私评测对象）；
7. 按被试存 `S{k}.npz`（`x_train_clean/x_train_sn/x_val/x_test/y/trial_ids`），
   全程先写临时目录再原子改名，manifest 记录滤波器系数、SN 参数、
   软件版本与生成脚本 sha256。

**随机性**：实验种子 N 同时控制 ① SN 编码/系数的抽样（`default_rng(N)`，
数据生成时固化）与 ② 训练集 shuffle（`RandomState(N)`，加载时）。
因此 `datasets/output/kul_sn_seed{N}` 与 `--seeds N` **一一对应**，
跑其它种子前必须先生成对应数据集（`main.py` 自动处理）。

**加载切窗**（`data/data_pooled.py`）：训练时才把连续段切成**不重叠窗**
（1/2/3/5 s，stride=窗长，末尾零头丢弃）——16 被试 pooled 拼接后按种子打乱。
2 s 窗样本量：train/val/test = 18560 / 2048 / 2304。条件 `no`/`sn`
（val/test 恒为干净数据）；自定义数据目录用 `--dataset-dir` 指定。

## 模型与超参（`config.MODEL_HP`）

| 模型 | 输入 | 优化器 / lr / wd | batch | 任务轮数 | 备注 |
|---|---|---|---|---|---|
| DARNet | 原始 64 通道 | Adam 5e-4 / 3e-4 | 32 | 100 | best-val；PCT 载体（paired λ=0.1，对齐 32 维中间层特征） |
| STAnet | 原始 64 通道 | Adam 1e-3 / 0 | 64 | 200 | 空间注意力 Conv + SE 门控；时间注意力 kqᵀ/√sample_len |
| FAConformer | 原始 64 通道 | Adam 5e-4 / 3e-4 | 32 | 100 | 内部 8 子带 FFT；主 CE + 1.0×8 分支辅助 CE |
| EEGNet | 原始 64 通道 | Adam 1e-3 / 5e-4 | 64 | 100 | Lawhern 标准容量 F1=8/D=2/F2=16；第 50 轮 lr×0.1 |
| MBSSFCC | 5 频段 log 功率 32×32 拓扑图 | RMSprop 3e-4 / 0 | 32 | 50 | Keras 式逐步衰减 decay=3e-4；论文未给 L2 系数，wd=0 |
| EEG-Graph Net | 原始 64 通道（kNN(k=3) 电极图） | Adam 1e-3 / 0 | 50 | 200 | J=10/attn8/hidden16 为原论文 Table I 网格内 pooled 调优 |

统一协议：16 被试 pooled；任务（2 类）与 UID（16 类）为**参数独立的双模型**
（同一架构新建两个实例，各自端到端训练）；任务 best-val 选轮，
UID 取末轮（默认上限 50，可用 `--uid-epochs` 全局覆盖）；
固定轮数无早停；各模型用其官方优化器、lr、batch，UID 攻击器跟随任务侧。

## 输出与取数

`results/{model}/seed{k}/bench_{model}_{w}s_{method}_nocsp_seed{k}_{时间戳}.json`
（`test_task_acc` / `task_sel_epoch` / `test_uid_acc` / `uid_sel_epoch`），
同名 `.log` 为逐 epoch 曲线，含 paired 的 `cos_dist`。同组多次运行会产生多份
时间戳文件，**取数按同组最新时间戳**。

## 复现性说明

代码开启 `cudnn.benchmark`：同环境重跑完全确定；跨软件栈/并行配置绝对值可能有
±1–3 点漂移（UID 末轮口径更敏感，±10 点量级）。论文报告 3 种子均值±标准差；
跨环境复现请固定软件栈，或关闭 benchmark 并开启确定性算法。
