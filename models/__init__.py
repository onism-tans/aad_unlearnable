# -*- coding: utf-8 -*-
"""models — 7 个 AAD 基线模型统一接口。

build_baseline(name, n_classes, seq_len) -> nn.Module；
input_mode(name) -> raw / mbss / s2m。
同一类既当任务模型（2 类）也当 UID 模型（16 类）。
"""
from .darnet import DARNetSingle
from .eegnet import EEGNetClassifier
from .stanet import STANetClassifier
from .mbssfcc import MBSSFCCClassifier
from .faconformer import FAConformerClassifier
from .eeggraphs import EEGGraphsNetClassifier
from .mhanet import MHANetClassifier
from .s2mformer import S2MFormerClassifier

# input 模式：raw=(B,64,T) 原始 64 通道；mbss=(B,5,32,32) 5 频段 log 功率图；
# s2m=双输入 (原始窗 (B,64,T), 5 频段 DE 拓扑图 (B,5,32,32))
BASELINES = {
    "darnet": dict(cls=lambda n, T: DARNetSingle(T, n), input="raw"),
    "eegnet": dict(cls=lambda n, T: EEGNetClassifier(n, T), input="raw"),
    "stanet": dict(cls=lambda n, T: STANetClassifier(n, T), input="raw"),
    "mbssfcc": dict(cls=lambda n, T: MBSSFCCClassifier(n, T), input="mbss"),
    "faconformer": dict(cls=lambda n, T: FAConformerClassifier(n, T),
                        input="raw"),
    "eeggraphs": dict(cls=lambda n, T: EEGGraphsNetClassifier(n, T),
                      input="raw"),
    "mhanet": dict(cls=lambda n, T: MHANetClassifier(n, T), input="raw"),
    "s2mformer": dict(cls=lambda n, T: S2MFormerClassifier(n, T),
                      input="s2m"),
}


def build_baseline(name, n_classes, seq_len, **kw):
    return BASELINES[name]["cls"](n_classes, seq_len, **kw)


def input_mode(name):
    return BASELINES[name]["input"]
