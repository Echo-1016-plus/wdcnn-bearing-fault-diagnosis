# 数控机床关键部件故障诊断：WDCNN 与多尺度改进的对比研究

深度学习课程设计（2026 秋季）配套代码。

本仓库基于开源项目 [TxgStars/wdcnn](https://github.com/TxgStars/wdcnn) 的 WDCNN 实现，复现了宽卷积核轴承故障诊断，并加入一个多尺度首层改进（MS-WDCNN）与三组对比实验（同分布 / 抗噪 / 跨负载）。

> **结论先行**：实验表明多尺度首层在本任务上**没有带来收益**，且在含噪条件下劣于基线。该负结果从反面印证了「宽卷积核即低通滤波器」这一设计前提，详见 `results/` 下的数据与报告。

---

## 一、来源与归属

| 内容 | 来源 |
|---|---|
| 原始代码 | [TxgStars/wdcnn](https://github.com/TxgStars/wdcnn)（PyTorch 版 WDCNN） |
| 模型思路 | Zhang W, Peng G, Li C, et al. *A New Deep Learning Model for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals*. Sensors, 2017, 17(2): 425 |
| 数据集 | CWRU Bearing Data Center（© Case Western Reserve University） |
| 原始仓库说明 | 见 `ORIGINAL_README.md` |

`preprocess.py`、`train.py`、`main.py` 为原始项目文件，未作修改，仅保留以便对照。
本仓库新增 `run_wdcnn.py`（实验入口），并对原实现中的两处问题做了修正（见第三节）。

---

## 二、目录结构

```
.
├── README.md                  本文件
├── ORIGINAL_README.md         原仓库说明（保留出处）
├── run_wdcnn.py               ★ 实验入口：WDCNN / MS-WDCNN，多目标评估
├── preprocess.py              原始预处理（读 .mat、滑窗切分、标签编码）
├── train.py                   原始训练循环
├── main.py                    原始网络定义与调度
├── 实验执行手册.md             实验步骤与参数说明
└── results/
    ├── exp_log.csv            全部 40 条实验结果
    ├── res_E1_wdcnn.json      基线完整结果（含混淆矩阵）
    ├── res_E1_ms.json         改进模型完整结果
    ├── fig_arch.png           两种模型结构对比
    ├── fig_curves.png         训练曲线
    ├── fig_antinoise_crossload.png  抗噪与跨负载
    ├── fig_confusion.png      混淆矩阵
    └── fig_tsne.png           t-SNE 特征可视化
```

---

## 三、相对原实现的改动

### 3.1 新增：`run_wdcnn.py`

| 能力 | 说明 |
|---|---|
| **MS-WDCNN** | 首层由单一 64 点宽核改为 16/32/64 三尺度并行卷积后拼接 |
| **跨工况标签一致映射** | 原实现按 `os.listdir` 顺序编号，不同负载目录顺序不一致会导致标签错配；改为按文件名关键字硬映射 |
| **展平维度自动推算** | 原代码硬编码 `nn.Linear(192, 100)`，改窗长即报错；改为运行期前向一次推算 |
| **一次训练、多目标评估** | 训练一次即在同分布 / 多个跨负载 / 多个噪声等级上分别评估，把 18 次训练压缩为 2 次 |

### 3.2 修正：数据泄漏

原 `preprocess.py` 对训练集与测试集**各自**拟合 `StandardScaler`，测试集信息参与自身标准化，属于数据泄漏。
`run_wdcnn.py` 改为仅在训练集上拟合、测试集沿用其统计量（`normal="strict"`）。该修正**不计入方法贡献**，仅用于得到可信基线。

### 3.3 训练设置

统一使用 `Adam, lr=1e-3, batch=128, epochs=20, seed=0`，报告末 5 轮平均准确率。
原代码默认 `lr=0.01` 会在训练中产生周期性精度塌陷（BatchNorm 运行统计量滞后于权重更新），本文以降学习率规避，未从机制上解决。

---

## 四、环境

```
Python      3.12.10
PyTorch     2.15.0+cpu
numpy       2.5.4
scipy       1.18.1
scikit-learn 1.8.0
matplotlib  3.10.8
```

CPU 即可完成全部实验，单个模型 20 轮训练约 1–2 分钟。

---

## 五、如何复现

### 5.1 准备数据

⚠️ **本仓库不包含数据集**（约 134 MB，超出 GitHub 合理范围）。请从以下任一途径获取：

- 原项目 [TxgStars/wdcnn](https://github.com/TxgStars/wdcnn) 的 `wdcnn/data/` 目录；
- CWRU 官网：<https://engineering.case.edu/bearingdatacenter>

获取后放到**与本仓库根目录同级**的位置（`run_wdcnn.py` 按自身所在目录查找 `data/`）：

```
.
├── run_wdcnn.py
└── data/
    ├── 0HP/   （10 个 .mat：正常 + 内圈/外圈/滚动体 × 3 种尺寸）
    ├── 1HP/
    ├── 2HP/
    └── 3HP/
```

### 5.2 运行

```python
import sys
sys.path.insert(0, r"本仓库根目录的路径")   # 含 run_wdcnn.py 的目录
import run_wdcnn as R

# 基线：同分布 + 三个跨负载 + 五个噪声等级
R.run(tag="E1_wdcnn", multiscale=False, epochs=20, lr=1e-3,
      test_dirs=["data/1HP", "data/2HP", "data/3HP"],
      noise_list=[0.0, 0.1, 0.3, 0.5, 0.7], seed=0)

# 改进模型（多尺度首层）
R.run(tag="E1_ms", multiscale=True, epochs=20, lr=1e-3,
      test_dirs=["data/1HP", "data/2HP", "data/3HP"],
      noise_list=[0.0, 0.1, 0.3, 0.5, 0.7], seed=0)
```

每次评估会自动追加一行到 `results/exp_log.csv`。

---

## 六、实验结果

### 6.1 同分布与跨负载（σ=0）

| 模型 | 0HP（同分布） | → 1HP | → 2HP | → 3HP | 跨负载均值 |
|---|---|---|---|---|---|
| WDCNN | 0.9980 | 0.8460 | 0.8930 | 0.8415 | 0.8602 |
| MS-WDCNN | 1.0000 | 0.7970 | 0.8605 | 0.8615 | 0.8397 |
| 差值（百分点） | +0.20 | −4.90 | −3.25 | +2.00 | −2.05 |

### 6.2 抗噪（0HP 测试集叠加高斯噪声）

| 模型 | σ=0 | σ=0.1 | σ=0.3 | σ=0.5 | σ=0.7 |
|---|---|---|---|---|---|
| WDCNN | 0.9980 | 0.9980 | 0.9637 | 0.6190 | 0.4997 |
| MS-WDCNN | 1.0000 | 1.0000 | 0.8813 | 0.5417 | 0.4217 |
| 差值（百分点） | +0.20 | +0.20 | −8.24 | −7.73 | −7.80 |

### 6.3 结果解读

1. **同分布任务已饱和**：两模型均接近满分，测试集 3000 个样本中基线仅错判 4 个；混淆矩阵完全对角，t-SNE 十类完全分离。此条件下准确率不具区分度。
2. **多尺度首层在抗噪上退化**：16 点窄核覆盖约 1.3 ms，频带远宽于 64 点宽核（约 5.3 ms），相当于在首层额外开辟一条高频通路，噪声由此进入后续网络。
3. **跨负载泛化存在明显落差**：同一模型换一个负载即掉落 13.8 个百分点，说明跨负载的精度损失主要来自工况偏移，而非模型容量不足。

---

## 七、说明

- 本仓库**不包含**原始项目附带的 `基于卷积神经网络的轴承故障诊断算法研究_张伟.caj`（第三方学位论文，版权归属原作者），如有需要请前往原仓库获取。
- 数据集版权归 Case Western Reserve University 所有，本仓库仅提供加载代码，不分发数据。
- 本仓库代码用于课程学习与研究复现。
