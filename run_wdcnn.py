# -*- coding: utf-8 -*-
"""WDCNN / MS-WDCNN 实验入口（深度学习课程设计）

设计要点
--------
1. 标签按文件名硬映射到 0-9，保证 0HP / 1HP / 2HP / 3HP 四个工况类别编号一致，
   否则跨工况实验会因 os.listdir 顺序不同而错配标签。
2. 标准化默认 strict（只在训练集拟合），修正原实现的数据泄漏。
3. 训练一次，可同时评估「同分布 + 多个跨工况 + 多个噪声等级」，
   避免重复训练（原本 18 次训练，现在只需 2 次）。
4. 展平维度运行期自动推算，改窗长/通道数不用手改 Linear。
5. 每次评估追加一行到 results/exp_log.csv。

Jupyter 用法
------------
    import sys; sys.path.insert(0, r"D:/Jupyter/projects/wdcnn/wdcnn")
    import run_wdcnn as R

    # 基线：同分布 + 三个跨工况
    R.run(tag="E1_wdcnn", test_dirs=["data/1HP", "data/2HP", "data/3HP"])

    # 改进模型 + 抗噪曲线（一次训练，5 个噪声等级）
    R.run(tag="E2_ms", multiscale=True, noise_list=[0, 0.1, 0.3, 0.5, 0.7])
"""
import csv
import json
import os
import time

import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE, "results")
os.makedirs(RESULT_DIR, exist_ok=True)
CSV_PATH = os.path.join(RESULT_DIR, "exp_log.csv")

LABELS = [("B007", 0), ("B014", 1), ("B021", 2),
          ("IR007", 3), ("IR014", 4), ("IR021", 5),
          ("OR007", 6), ("OR014", 7), ("OR021", 8),
          ("normal", 9)]


def label_of(fname):
    name = os.path.basename(fname).lower()
    for key, lab in LABELS:
        if key.lower() in name:
            return lab
    raise ValueError("无法识别类别: " + fname)


def read_mat_dir(path):
    from scipy import io
    data = {}
    for f in sorted(os.listdir(path)):
        if not f.lower().endswith(".mat"):
            continue
        raw = io.loadmat(os.path.join(path, f))
        for k in raw.keys():
            if "DE" in k:
                data[f] = np.asarray(raw[k]).ravel()
                break
    if not data:
        raise FileNotFoundError("目录下没有 .mat 文件: " + path)
    return data


def slice_train(data, length, number, ratio=0.7, enc_step=28):
    X, Y = [], []
    n_tr = int(number * ratio)
    enc_times = max(1, length // enc_step)
    for fname in sorted(data):
        sig, lab = data[fname], label_of(fname)
        L = len(sig)
        hi = max(1, int(L * ratio) - 2 * length)
        cnt = 0
        while cnt < n_tr:
            start = int(np.random.randint(0, hi))
            for _ in range(enc_times):
                if cnt >= n_tr:
                    break
                w = sig[start:start + length]
                if len(w) == length:
                    X.append(w)
                    Y.append(lab)
                    cnt += 1
                start += enc_step
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.int64)


def slice_test_time(data, length, number, ratio=0.7):
    X, Y = [], []
    n_te = number - int(number * ratio)
    for fname in sorted(data):
        sig, lab = data[fname], label_of(fname)
        L = len(sig)
        lo, hi = int(L * ratio), max(int(L * ratio) + 1, L - length)
        for _ in range(n_te):
            start = int(np.random.randint(lo, hi))
            w = sig[start:start + length]
            if len(w) == length:
                X.append(w)
                Y.append(lab)
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.int64)


def slice_test_any(data, length, number):
    X, Y = [], []
    for fname in sorted(data):
        sig, lab = data[fname], label_of(fname)
        hi = max(1, len(sig) - length)
        for _ in range(number):
            start = int(np.random.randint(0, hi))
            w = sig[start:start + length]
            if len(w) == length:
                X.append(w)
                Y.append(lab)
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.int64)


def _std(v):
    s = v.std(0)
    return np.where(s < 1e-8, 1.0, s)


def _flat_dim(module, length):
    with torch.no_grad():
        out = module(torch.zeros(2, 1, length))
    return int(out.shape[1] * out.shape[2])


def _init_weights(m):
    if type(m) in (nn.Linear, nn.Conv1d):
        nn.init.xavier_uniform_(m.weight)


class MSFront(nn.Module):
    """多尺度首层：多个核长的卷积分支并联后拼接。"""

    def __init__(self, kernels, stride, per_branch=16):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(1, per_branch, k, stride, (k - stride) // 2) for k in kernels])

    def forward(self, x):
        return torch.cat([b(x) for b in self.branches], dim=1)


def build_wdcnn(length, kernel=64, stride=16, padding=24, channels=(16, 32, 64, 64, 64)):
    n = len(channels)
    body, in_ch = [], 1
    for i, c in enumerate(channels):
        k = kernel if i == 0 else 3
        s = stride if i == 0 else 1
        p = padding if i == 0 else (0 if i == n - 1 else 1)
        body += [nn.Conv1d(in_ch, c, k, s, p), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2, 2)]
        in_ch = c
    body = nn.Sequential(*body)
    fd = _flat_dim(body, length)
    return nn.Sequential(body, nn.Flatten(), nn.Linear(fd, 100), nn.ReLU(), nn.Linear(100, 10))


def build_ms_wdcnn(length, kernels=(16, 32, 64), stride=8, per_branch=16,
                   channels=(32, 64, 64, 64)):
    front = nn.Sequential(
        MSFront(kernels, stride, per_branch),
        nn.BatchNorm1d(per_branch * len(kernels)), nn.ReLU(), nn.MaxPool1d(2, 2))
    tail, in_ch = [], per_branch * len(kernels)
    for c in channels:
        tail += [nn.Conv1d(in_ch, c, 3, 1, 1), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2, 2)]
        in_ch = c
    full = nn.Sequential(front, nn.Sequential(*tail))
    fd = _flat_dim(full, length)
    return nn.Sequential(full, nn.Flatten(), nn.Linear(fd, 100), nn.ReLU(), nn.Linear(100, 10))


def evaluate(net, loader, device):
    net.eval()
    correct = total = 0
    preds = []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = net(X)
            preds.append(out.argmax(1).cpu())
            correct += (out.argmax(1) == y.argmax(1)).sum().item()
            total += X.size(0)
    return correct / max(total, 1), torch.cat(preds).numpy()


def _append_csv(row):
    exists = os.path.exists(CSV_PATH)
    fields = ["tag", "model", "train_dir", "test_dir", "noise_std", "length", "number",
              "lr", "epochs", "seed", "acc", "train_seconds", "normal"]
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


def run(tag="run", multiscale=False, epochs=20, lr=1e-3, batch_size=128,
        length=2048, number=1000, test_number=200, seed=0, normal="strict",
        data_dir=None, noise_list=None, test_dirs=None,
        make_plot=True, verbose=True):
    """训练一次模型，并在多个目标域 / 噪声等级上评估。

    参数
    ----
    multiscale : True 用 MS-WDCNN，False 用 WDCNN
    lr         : 学习率，默认 1e-3（原实现 0.01 会震荡）
    normal     : strict（只用训练集拟合）/ leak（原实现）/ none
    noise_list : 测试噪声 sigma 列表，如 [0, 0.1, 0.3, 0.5, 0.7]
    test_dirs  : 跨工况测试目录列表，如 ["data/1HP", "data/2HP"]；
                 给定时不再评估同分布
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    def _abs(p):
        return p if os.path.isabs(p) else os.path.join(BASE, p)

    train_path = _abs(data_dir) if data_dir else os.path.join(BASE, "data", "0HP")
    train_name = os.path.basename(train_path.rstrip("\\/"))

    t0 = time.time()
    tr_data = read_mat_dir(train_path)
    Xtr, Ytr = slice_train(tr_data, length, number)
    Xsd, Ysd = slice_test_time(tr_data, length, number)

    m_tr, s_tr = Xtr.mean(0), _std(Xtr)

    def _scale(X, mode):
        if mode == "strict":
            return (X - m_tr) / s_tr
        if mode == "leak":
            return (X - X.mean(0)) / _std(X)
        return X

    Xtr = _scale(Xtr, normal)
    Xsd = _scale(Xsd, normal)

    # 同分布始终评估；给了 test_dirs 就再追加各跨工况目标域
    targets = [(train_name, Xsd, Ysd)]
    if test_dirs:
        for d in test_dirs:
            p = _abs(d)
            Xc, Yc = slice_test_any(read_mat_dir(p), length, test_number)
            targets.append((os.path.basename(p.rstrip("\\/")), _scale(Xc, normal), Yc))

    sigmas = [float(x) for x in (noise_list if noise_list is not None else [0.0])]
    load_s = time.time() - t0
    if verbose:
        print("  数据: train %s | 目标域 %s | sigma %s | %.1fs"
              % (Xtr.shape, [t[0] for t in targets], sigmas, load_s))

    Xtr_t = torch.from_numpy(Xtr).float()[:, None, :]
    Ytr_t = torch.from_numpy(np.eye(10, dtype=np.float32)[Ytr])
    train_iter = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr_t, Ytr_t), batch_size=batch_size, shuffle=True)

    net = build_ms_wdcnn(length) if multiscale else build_wdcnn(length)
    net.apply(_init_weights)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    n_param = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()

    def eval_one(X, Y, sigma, want_pred=False):
        Xt = torch.from_numpy(X).float()[:, None, :]
        if sigma > 0:
            gen = torch.Generator().manual_seed(seed)
            Xt = Xt + torch.randn(Xt.shape, generator=gen) * sigma
        Yt = torch.from_numpy(np.eye(10, dtype=np.float32)[Y])
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(Xt, Yt), batch_size=batch_size, shuffle=False)
        acc, pred = evaluate(net, loader, device)
        return (acc, pred) if want_pred else acc

    primary = targets[0][0]
    hist = {"epoch": [], "loss": [], "train_acc": [], "test_acc": []}
    t1 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        tot = corr = seen = 0
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            out = net(X)
            loss = lossf(out, y)
            loss.backward()
            opt.step()
            tot += loss.item() * X.size(0)
            corr += (out.argmax(1) == y.argmax(1)).sum().item()
            seen += X.size(0)
        acc_now = eval_one(*targets[0][1:], sigmas[0])
        hist["epoch"].append(ep)
        hist["loss"].append(round(tot / seen, 4))
        hist["train_acc"].append(round(corr / seen, 4))
        hist["test_acc"].append(round(float(acc_now), 4))
        if verbose:
            print("  epoch %2d/%d  loss %.4f  train %.4f  %s %.4f"
                  % (ep, epochs, tot / seen, corr / seen, primary, acc_now))
    train_s = time.time() - t1

    table, cm = {}, None
    for name, X, Y in targets:
        table[name] = {}
        for sg in sigmas:
            want = (name == primary and sg == sigmas[0])
            out = eval_one(X, Y, sg, want_pred=want)
            acc = out[0] if want else out
            if want:
                cm = np.zeros((10, 10), dtype=int)
                for t_, p_ in zip(Y, out[1]):
                    cm[int(t_), int(p_)] += 1
            table[name][sg] = round(float(acc), 4)
            _append_csv({"tag": tag, "model": "MS-WDCNN" if multiscale else "WDCNN",
                         "train_dir": train_name, "test_dir": name, "noise_std": sg,
                         "length": length, "number": number, "lr": lr, "epochs": epochs,
                         "seed": seed, "acc": table[name][sg],
                         "train_seconds": round(train_s, 1), "normal": normal})
            if verbose:
                print("  >> %-4s sigma=%.1f  acc=%.4f" % (name, sg, acc))

    accs = hist["test_acc"]
    res = {"tag": tag, "model": "MS-WDCNN" if multiscale else "WDCNN",
           "history": hist, "table": table, "confusion_matrix": cm.tolist() if cm is not None else None,
           "test_acc": float(accs[-1]), "last5_mean": round(float(np.mean(accs[-5:])), 4),
           "train_seconds": round(train_s, 1), "n_params": n_param,
           "params": {"length": length, "number": number, "lr": lr, "seed": seed,
                      "normal": normal, "multiscale": multiscale, "sigmas": sigmas}}

    with open(os.path.join(RESULT_DIR, "res_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    if make_plot:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        ax[0].plot(hist["epoch"], hist["loss"], "m-o", ms=3)
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss"); ax[0].grid(True)
        ax[1].plot(hist["epoch"], hist["train_acc"], "g-.", label="train acc")
        ax[1].plot(hist["epoch"], hist["test_acc"], "r-", label="test acc")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
        ax[1].legend(); ax[1].grid(True); ax[1].set_title(tag)
        fig.tight_layout()
        png = os.path.join(RESULT_DIR, "curve_%s.png" % tag)
        fig.savefig(png, dpi=140)
        plt.show()
        plt.close(fig)
        if verbose:
            print("  曲线:", png)

    if verbose:
        print("  [%s] 参数 %d  训练 %.1fs  末轮 %.4f  末5轮均值 %.4f"
              % (tag, n_param, train_s, res["test_acc"], res["last5_mean"]))
    global LAST_NET
    LAST_NET = net
    return res
