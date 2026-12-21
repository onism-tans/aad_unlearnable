# 示例模型权重（KUL-AAD，2 s 窗，seed 0）

本目录仅保留 4 个轻量代表性权重供快速测试与审稿复核；其余实验产物默认被 `.gitignore` 忽略。所有权重均在 0.1–50 Hz 滤波后的原始 64 通道输入上端到端训练，未使用逐被试 CSP 预处理。

| 文件 | 模型 / 条件 | 测试精度 | 说明 |
|---|---|---|---|
| `task_darnet_2s_paired.pt` | DARNet + PCT（配对一致性训练，λ=0.1） | AAD **90.67%** | 2 s 窗 seed 0，配对表示对齐后反超干净基线 |
| `uid_darnet_2s_sn.pt` | DARNet 同构 UID 攻击器（16 类） | UID **6.25%** | 在 SN 扰动训练集上训练，接近 6.25% 随机水平 |
| `task_eegnet_2s_sn.pt` | EEGNet（标准容量 F1=8/D=2/F2=16） | AAD **77.34%** | 2 s 窗 seed 0，SN 扰动条件 |
| `uid_eegnet_2s_sn.pt` | EEGNet 同构 UID 攻击器（16 类） | UID **6.60%** | 2 s 窗 seed 0，SN 扰动条件 |

加载方式：根据文件前缀实例化 `models/darnet.py`（`DARNet`）或 `models/eegnet.py`（`EEGNet`，`n_classes=2` 对应任务头、`n_classes=16` 对应身份识别头），输入张量形状为 `(B, 64, 256)`（128 Hz × 2 s）。
