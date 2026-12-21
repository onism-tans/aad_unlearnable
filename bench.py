# -*- coding: utf-8 -*-
"""bench.py — 7 个 AAD 模型 × 双任务（任务 / UID）统一评测。

- 数据：datasets/output/kul_sn_seed{N}（0.1-50Hz 带通 + 50Hz 陷波，
  8 样本/位 SN 方波，无 z-score），16 被试 pooled，加载时切不重叠窗；
- 每个模型训练两个参数独立的实例：任务（2 类，best-val 选轮）/ UID（16 类，默认 50 轮取末轮）；
- 各模型采用 config.MODEL_HP 中论文/官方口径的优化器、lr、batch 与调度器，固定轮数训练；
- 输出按 results/{model}/seed{k}/ 存放并逐组生成时间戳；每次运行均重新训练，不跳过已有组。

模型输入差异由 models.input_mode 处理：
    raw   -> (B,64,T) 原始窗（darnet/eegnet/stanet/faconformer/eeggraphs）
    mbss  -> (B,5,32,32) 5 频段 log 功率拓扑图（mbssfcc）
"""
import argparse
import csv
import datetime
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import config as C
from models import build_baseline, input_mode, BASELINES
from data.topo import load_topo_cached
from data.data_pooled import load_pooled, npz_dir

torch.backends.cudnn.benchmark = True
torch.set_num_threads(int(os.environ.get("BENCH_CPU_THREADS", "16")))
DEV = torch.device("cuda")


def _dev(t):
    return t.to(DEV, non_blocking=True)


def _sn_meta(seed):
    path = os.path.join(os.path.normpath(npz_dir(seed)), "manifest.json")
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        return (f"SN扰动幅度 k={m['noise']['amplitude']:g}, "
                f"band={m['filter']['band_hz'][0]:g}-{m['filter']['band_hz'][1]:g}Hz")
    except Exception:
        return "manifest.json缺失，无法读取SN扰动幅度"


def log_run_header(log, mdl, w, m, seed, args):
    import platform
    fs = C.DATASETS["kul"]["fs"]
    mode = input_mode(mdl)
    try:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        gpu = "unknown"
    log("=" * 72)
    log(f"运行配置 | {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        f" | model={mdl} | window={w:g}s({int(w * fs)}样本@{fs}Hz)"
        f" | method={m} | seed={seed}")
    log(f"数据: {os.path.normpath(npz_dir(seed))}"
        f" | 16被试 pooled | {_sn_meta(seed)}")
    log("切分与切窗: 每trial整段0.1-50Hz滤波后时序硬切 81%/9%/10%"
        "(37324/4148/4608样本) -> 不重叠切窗(stride=窗长, 0%重叠, 末尾零头丢弃);"
        " 仅训练集按seed打乱")
    hp = C.MODEL_HP[mdl]
    n_ep = args.epochs or hp["epochs"]
    loss_desc = "主CE + 1.0×8分支辅助CE" if mdl == "faconformer" else "CE"
    uid_ep = UID_EPOCHS_EXACT if UID_EPOCHS_EXACT else hp.get("uid_epochs", min(n_ep, C.UID_MAX_EPOCH))
    log(f"训练超参({mdl}): {hp}"
        f" | 任务epochs={n_ep}, UID_epochs={uid_ep} | 固定轮数 | loss={loss_desc}"
        " | UID攻击器同优化器/lr/batch")
    if m == "paired":
        log(f"选模/配对: 任务(2类)取 best-val; paired λ={args.pair_weight:g}"
            "(干净+SN同批拼接, 对齐32维中间层stack1/stack2时序均值的余弦相似度); 不训练UID")
    else:
        mode_str = ("--uid-only=ON(跳过任务训练)" if args.uid_only else
                    "--task-only=ON(跳过UID训练)" if args.task_only else
                    "任务+UID双训")
        log(f"选模: 任务(2类)存 best-val | UID(16类){uid_ep}轮取最后一轮"
            f" | {mode_str}")
    log(f"输入模式: {mode} | UID与任务同输入")
    log(f"环境: Python {platform.python_version()} | torch {torch.__version__}"
        f" | {gpu}")
    log("=" * 72)


UID_EPOCHS_EXACT = None   # 命令行 --uid-epochs 显式指定时按该轮数训练 UID


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_inputs(window_s, method, seed, mode):
    """返回 tr/va/te 三个 split，各为 (inputs_tuple, y, s)。"""
    (x_tr, y_tr, s_tr), va, te = load_pooled(window_s, method, seed)
    if mode == "raw":
        return ((x_tr,), y_tr, s_tr), ((va[0],), va[1], va[2]), \
            ((te[0],), te[1], te[2])
    if mode == "mbss":
        t_tr, t_va, t_te = load_topo_cached(window_s, method,
                                            list(range(5)), seed, kind="log")
        return ((t_tr,), y_tr, s_tr), ((t_va,), va[1], va[2]), \
            ((t_te,), te[1], te[2])
    if mode == "s2m":
        # S²M-Former 双输入：时间支路=原始窗 (N,64,win)，频率支路=5频段 DE 拓扑图
        d_tr, d_va, d_te = load_topo_cached(window_s, method,
                                            list(range(5)), seed, kind="de")
        return ((x_tr, d_tr), y_tr, s_tr), ((va[0], d_va), va[1], va[2]), \
            ((te[0], d_te), te[1], te[2])
    raise ValueError(mode)


def build_optimizer(model, hp, n_epochs=None):
    cls = {"adam": optim.Adam, "adamw": optim.AdamW,
           "rmsprop": optim.RMSprop}[hp["opt"]]
    opt = cls(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = None
    total_ep = n_epochs or hp["epochs"]
    if hp.get("sched") == "keras_decay":
        d = hp["decay"]
        sched = optim.lr_scheduler.LambdaLR(
            opt, lambda step: 1.0 / (1.0 + d * step))   # Keras decay 语义(按 step)
    elif hp.get("sched") == "chen_decay":
        sched = optim.lr_scheduler.LambdaLR(
            opt, lambda ep: 0.01 if ep >= 100 else (0.1 if ep >= 50 else 1.0))
    elif hp.get("sched") == "cosine":
        sched = optim.lr_scheduler.LambdaLR(
            opt, lambda ep: 0.5 * (1 + math.cos(math.pi * min(ep, total_ep) / total_ep)))
    elif hp.get("sched") == "cosine_wr_10":
        sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=10, T_mult=2, eta_min=hp["lr"] / 10)
    elif hp.get("sched") == "cosine_wr_s2m":
        sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=30, T_mult=3, eta_min=hp["lr"] * 3 / 10)
    return opt, sched


def make_loader(inputs, labels, shuffle, batch):
    arrays = [torch.from_numpy(a) for a in inputs] + \
        [torch.from_numpy(labels)]
    return DataLoader(TensorDataset(*arrays), batch_size=batch,
                      shuffle=shuffle, drop_last=shuffle,
                      num_workers=2, pin_memory=True,
                      persistent_workers=True)


def acc_on(model, loader, device="cuda"):
    model.eval()
    ok, n = 0, 0
    with torch.no_grad():
        for *bx, by in loader:
            bx = [_dev(t) for t in bx]
            out = model(*bx)
            ok += (out.argmax(1).cpu() == by).sum().item()
            n += len(by)
    return ok / n


def train_one(model_name, n_classes, seq_len, data_tr, lab_tr, data_va,
              lab_va, data_te, lab_te, epochs, log, name, select,
              save_path, build_kwargs=None):
    hp = C.MODEL_HP[model_name]
    train_loader = make_loader(data_tr, lab_tr, True, hp["batch"])
    va_loader = make_loader(data_va, lab_va, False, hp["batch"])
    te_loader = make_loader(data_te, lab_te, False, hp["batch"])

    model = build_baseline(model_name, n_classes, seq_len,
                           **(build_kwargs or {})).cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer(model, hp, n_epochs=epochs)
    log(f"  [{name}] 超参({model_name}): {hp}")

    best_va, best_state, best_epoch = -1., None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, ok, n = 0., 0, 0
        for *bx, by in train_loader:
            bx = [_dev(t) for t in bx]
            by = _dev(by)
            if model_name == "faconformer":
                from models.faconformer import AUX_LAMBDA
                out, aux = model.forward_with_aux(*bx)
                loss = criterion(out, by) + AUX_LAMBDA * sum(
                    criterion(a, by) for a in aux) / len(aux)
            else:
                out = model(*bx)
                loss = criterion(out, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(by)
            ok += (out.argmax(1) == by).sum().item()
            n += len(by)
            if hp.get("sched") == "keras_decay":
                scheduler.step()
        if scheduler is not None and hp.get("sched") != "keras_decay":
            scheduler.step()
        va_acc = acc_on(model, va_loader)
        te_acc = acc_on(model, te_loader)
        log(f"  [{name}] epoch {epoch:3d} | train loss {loss_sum / n:.4f} "
            f"acc {ok / n:.4f} | val acc {va_acc:.4f} | test acc {te_acc:.4f}")
        if select == "best_val" and va_acc > best_va:
            best_va, best_epoch = va_acc, epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

    if select == "best_val":
        model.load_state_dict(best_state)
        log(f"  [{name}] 选验证最优: val {best_va:.4f} @ epoch {best_epoch}")
    else:
        log(f"  [{name}] 用最后一轮 epoch {epochs} 的参数")
    torch.save(model.state_dict(), save_path)
    final_te = acc_on(model, te_loader)
    log(f"  [{name}] FINAL test acc {final_te:.4f}")
    return final_te, (best_epoch if select == "best_val" else epochs)


def _darnet_mid_forward(model, x):
    """与 train_benchmark_v1.py 一致：返回 logits 和 32 维中间特征（两级 AttnRefine 时序均值）。"""
    embedded = model.token_embedding(x)
    first, shallow = model.stack1(embedded)
    second, deep = model.stack2(first)
    logits = model.fc(torch.cat((shallow, deep), dim=-1))
    features = torch.cat((first.mean(dim=1), second.mean(dim=1)), dim=-1)
    return logits, features


def run_paired(model_name, window_s, seed, epochs, pair_weight, model_dir,
               log=print):
    """paired 一致性训练（创新点，仅 DARNet）：同一窗口的干净版+SN版配对进模型，
    loss = CE + λ(1 - cos(feat_clean, feat_sn))，对齐两级 AttnRefine 的 32 维时序均值，
    val/test 用干净数据，不训练 UID。"""
    if model_name != "darnet":
        raise ValueError(f"paired 的 32 维中间特征对齐仅支持 DARNet，不支持 {model_name}")
    epochs = epochs or C.MODEL_HP[model_name]["epochs"]
    set_seed(seed)
    mode = input_mode(model_name)
    seq_len = int(C.DATASETS["kul"]["fs"] * window_s)
    (tr_no, y_tr, s_tr), (va_x, y_va, s_va), (te_x, y_te, s_te) = \
        get_inputs(window_s, "no", seed, mode)
    (tr_sn, _, _), _, _ = get_inputs(window_s, "sn", seed, mode)
    assert len(y_tr) == len(tr_sn[0]), "no/sn 训练窗未对齐"
    log(f"[paired] 模型 {model_name} (输入 {mode}) | train {len(y_tr)} 对 | "
        f"pair_weight {pair_weight} | 对齐特征: 32维中间层")

    model = build_baseline(model_name, 2, seq_len).cuda()
    criterion = nn.CrossEntropyLoss()
    hp = C.MODEL_HP[model_name]
    optimizer, psched = build_optimizer(model, hp, n_epochs=epochs)
    pair_loader = DataLoader(
        TensorDataset(*[torch.from_numpy(a) for a in tr_no],
                      *[torch.from_numpy(a) for a in tr_sn],
                      torch.from_numpy(y_tr)),
        batch_size=hp["batch"] // 2, shuffle=True, drop_last=True,
        num_workers=2, pin_memory=True, persistent_workers=True)
    va_loader = make_loader(va_x, y_va, False, hp["batch"])
    te_loader = make_loader(te_x, y_te, False, hp["batch"])

    best_va, best_state, best_epoch = -1., None, 0
    n_in = len(tr_no)
    for epoch in range(1, epochs + 1):
        model.train()
        ce_sum, pair_sum, ok, n = 0., 0., 0, 0
        for batch in pair_loader:
            x_no = [_dev(t) for t in batch[:n_in]]
            x_sn = [_dev(t) for t in batch[n_in:2 * n_in]]
            by = _dev(batch[-1])
            x_cat = [torch.cat([a, b]) for a, b in zip(x_no, x_sn)]
            out, feat = _darnet_mid_forward(model, x_cat[0])
            f_no, f_sn = feat.chunk(2)
            ce = criterion(out, by.repeat(2))
            cos = 1 - torch.nn.functional.cosine_similarity(f_no, f_sn,
                                                            dim=-1).mean()
            loss = ce + pair_weight * cos
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ce_sum += ce.item() * len(by) * 2
            pair_sum += cos.item() * len(by)
            ok += (out.argmax(1) == by.repeat(2)).sum().item()
            n += len(by) * 2
        va_acc = acc_on(model, va_loader)
        te_acc = acc_on(model, te_loader)
        log(f"  [paired] epoch {epoch:3d} | train ce {ce_sum / n:.4f} "
            f"cos_dist {pair_sum / (n / 2):.4f} acc {ok / n:.4f} | "
            f"val acc {va_acc:.4f} | test acc {te_acc:.4f}")
        if va_acc > best_va:
            best_va, best_epoch = va_acc, epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(
        model_dir, f"task_{model_name}_{window_s:g}s_paired.pt"))
    task_acc = acc_on(model, te_loader)
    log(f"  [paired] 选验证最优: val {best_va:.4f} @ ep{best_epoch} | "
        f"FINAL task acc {task_acc:.4f}")
    return dict(model=model_name, window=window_s, method="paired",
                seed=seed, epochs=epochs, pair_weight=pair_weight,
                test_task_acc=task_acc, task_sel_epoch=best_epoch,
                test_uid_acc=float("nan"), uid_sel_epoch=0)


def run(model_name, window_s, method, seed, epochs, model_dir, log=print,
        uid_only=False, task_only=False):
    epochs = epochs or C.MODEL_HP[model_name]["epochs"]
    set_seed(seed)
    mode = input_mode(model_name)
    seq_len = int(C.DATASETS["kul"]["fs"] * window_s)
    (tr_x, y_tr, s_tr), (va_x, y_va, s_va), (te_x, y_te, s_te) = \
        get_inputs(window_s, method, seed, mode)
    log(f"模型 {model_name} (输入 {mode}) | train {len(y_tr)} / "
        f"val {len(y_va)} / test {len(y_te)}")

    if uid_only:
        task_acc, task_ep = float("nan"), 0
        log("（--uid-only：跳过任务模型训练）")
    else:
        log(f"训练任务模型（2 类，保存验证最优；输入 {mode}）")
        task_acc, task_ep = train_one(
            model_name, 2, seq_len, tr_x, y_tr, va_x, y_va, te_x, y_te,
            epochs, log, "task", "best_val",
            os.path.join(model_dir,
                         f"task_{model_name}_{window_s:g}s_{method}.pt"))
    if task_only:
        uid_acc, uid_ep = float("nan"), 0
        log("（--task-only：跳过 UID 模型训练）")
    else:
        # 切断与任务训练共享的随机数流：UID 的初始化/batch 顺序从种子起点重新取，
        # 使双训与 --uid-only 两种跑法的 UID 结果逐位一致
        set_seed(seed)
        uid_epochs = UID_EPOCHS_EXACT if UID_EPOCHS_EXACT else C.MODEL_HP[model_name].get("uid_epochs", min(epochs, C.UID_MAX_EPOCH))
        log(f"训练 UID 模型（16 类，{uid_epochs} 轮取最后一轮；输入 {mode}）")
        uid_acc, uid_ep = train_one(
            model_name, C.DATASETS["kul"]["n_subj"], seq_len,
            tr_x, s_tr, va_x, s_va, te_x, s_te,
            uid_epochs, log, "uid", "last",
            os.path.join(model_dir,
                         f"uid_{model_name}_{window_s:g}s_{method}.pt"))
    log(f"RESULT task {task_acc:.4f}@ep{task_ep} | "
        f"uid {uid_acc:.4f}@ep{uid_ep}")
    return dict(model=model_name, window=window_s, method=method, seed=seed,
                epochs=epochs,
                uid_epochs=UID_EPOCHS_EXACT if UID_EPOCHS_EXACT else C.MODEL_HP[model_name].get("uid_epochs", min(epochs, C.UID_MAX_EPOCH)),
                test_task_acc=task_acc,
                task_sel_epoch=task_ep, test_uid_acc=uid_acc,
                uid_sel_epoch=uid_ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(BASELINES))
    ap.add_argument("--windows", type=float, nargs="+", default=C.WINDOWS)
    ap.add_argument("--methods", nargs="+",
                    default=["no", "sn", "paired"],
                    help="no / sn / paired(配对一致性训练，不训UID)")
    ap.add_argument("--pair-weight", type=float, default=0.1,
                    help="paired 一致性损失权重 λ")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=None,
                    help="覆盖各模型论文轮数；默认按 MODEL_HP")
    ap.add_argument("--uid-epochs", type=int, default=None,
                    help="精确指定 UID 攻击器轮数（默认 min(任务轮数, UID_MAX_EPOCH=50)）")
    only_grp = ap.add_mutually_exclusive_group()
    only_grp.add_argument("--uid-only", action="store_true",
                          help="只训练/评估 UID 模型，跳过任务模型")
    only_grp.add_argument("--task-only", action="store_true",
                          help="只训练/评估 BCI 任务模型（2类），跳过 UID 模型")
    ap.add_argument("--dataset-dir", default=None,
                    help="自定义数据集目录（如加大 --amplitude 生成的目录）；默认按 seed 读 kul_sn_seed{N}")
    args = ap.parse_args()
    global UID_EPOCHS_EXACT
    if args.uid_epochs:
        UID_EPOCHS_EXACT = args.uid_epochs   # 显式指定 UID 轮数，不受任务轮数上限截断
        print(f"[config] UID epochs -> {UID_EPOCHS_EXACT} (exact)")
    if args.dataset_dir:
        import data.data_pooled as data_pooled
        data_pooled.DATASET_DIR_OVERRIDE = os.path.abspath(args.dataset_dir)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(C.RESULTS_DIR, f"summary_bench_{ts}.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["model", "window", "method", "seed", "test_task_acc",
             "task_sel_epoch", "test_uid_acc", "uid_sel_epoch"])

    # 优先级：先跑完一个 seed 的全部窗口与模型，再切下一个 seed
    for seed in args.seeds:
        for w in args.windows:
            for m in args.methods:
                if m == "paired" and seed != args.seeds[0]:
                    continue
                for mdl in args.models:
                    mdl_dir = os.path.join(C.RESULTS_DIR, mdl, f"seed{seed}")
                    model_dir = os.path.join(mdl_dir, "models")
                    os.makedirs(model_dir, exist_ok=True)
                    uo = "_uidonly" if args.uid_only else ""
                    to = "_taskonly" if args.task_only else ""
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    tag = (f"bench_{mdl}_{w:g}s_{m}{uo}{to}_seed{seed}"
                           f"_{ts}")
                    json_path = os.path.join(mdl_dir, tag + ".json")
                    print(f"\n##### {mdl} | {w:g}s | {m} | seed {seed} #####",
                          flush=True)
                    log_path = os.path.join(mdl_dir, tag + ".log")
                    open(log_path, "w", encoding="utf-8").close()

                    def log(msg):
                        print(msg, flush=True)
                        with open(log_path, "a", encoding="utf-8") as f:
                            f.write(msg + "\n")

                    log_run_header(log, mdl, w, m, seed, args)

                    try:
                        n_ep = args.epochs or C.MODEL_HP[mdl]["epochs"]
                        if m == "paired":
                            res = run_paired(mdl, w, seed, n_ep,
                                             args.pair_weight, model_dir, log=log)
                        else:
                            res = run(mdl, w, m, seed, n_ep,
                                      model_dir, log=log,
                                      uid_only=args.uid_only,
                                      task_only=args.task_only)
                    except Exception:
                        import traceback
                        log(traceback.format_exc())
                        continue
                    with open(json_path, "w") as f:
                        json.dump(res, f, indent=2)
                    with open(csv_path, "a", newline="") as f:
                        csv.writer(f).writerow(
                            [mdl, w, m, seed,
                             f"{res['test_task_acc']:.4f}",
                             res["task_sel_epoch"],
                             "" if m == "paired" else f"{res['test_uid_acc']:.4f}",
                             res["uid_sel_epoch"]])
                    uid_msg = (" | uid " + f"{res['test_uid_acc']:.4f}"
                               if m != "paired" else "")
                    print(f"[完成] {mdl} {w:g}s {m}: "
                          f"task {res['test_task_acc']:.4f}{uid_msg}", flush=True)


if __name__ == "__main__":
    main()
