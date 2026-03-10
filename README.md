# Bayesian Post-Fault Dynamic Trajectory Prediction

论文
``` bash
B. Tan and J. Zhao, "Bayesian Post-Fault Power System Dynamic Trajectory Prediction," in IEEE Transactions on Power Systems, vol. 40, no. 5, pp. 3793-3805, Sept. 2025, doi: 10.1109/TPWRS.2025.3534232. 
```
的非官方复现：

- 基于**ANDES** 生成故障后动态样本；
- 基于**PyTorch + GPyTorch** 实现论文中的检测器、SVDKR 风格回归器和集成预测框架。

## 1. 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
## 2. 数据准备

先拉取 ANDES 提供的 IEEE 9-bus 算例到本项目（也提供了IEEE 39算例配置文件）：

```bash
python scripts/fetch_andes_ieee9.py
```

会复制到：

- `cases/wscc9.xlsx`
- `cases/wscc9.raw`

然后用 IEEE9 配置生成数据：

```bash
python main.py generate --config configs/example_ieee9.yaml
```

或继续使用你自己的算例配置：

```bash
python main.py generate --config configs/example_ieee39.yaml
```

程序会按配置枚举：

- 运行点缩放
- 故障母线
- 故障持续时间
- 线路 N-1 切除

并输出：

- `all_cases.npz`：全量样本
- `stable_cases.npz`
- `unstable_cases.npz`
- `correction_gen_*.npz`
- `metadata.csv`

论文将输入定义为故障切除后前 `T1` 个时刻的代数量测 `z_I`，加上拓扑向量 `G = [|Y11|, ..., |YNN|]`；输出为之后 `T - T1 + 1` 个时刻所有机组的转子角与转速轨迹。论文的完整框架还包含一个失步机组检测器，以及 `dG + 2` 个 SVDKR 组成的集成机制。

## 3. 训练

```bash
python main.py train --config configs/example_ieee39.yaml --data outputs/ieee39/all_cases.npz --workdir runs/ieee39
```

训练内容：

- `detector.pt`：失步机组检测器
- `stable_svdk.pt`：稳定场景主回归器
- `unstable_svdk.pt`：失稳场景主回归器
- `correction_gen_{i}.pt`：每台机组的校正器
- `normalizers.pkl`：标准化器
- `training_summary.json`

检测器结构按论文实现为：`z_I` 两层卷积，`G` 两层全连接 `128-64`，融合层 256，再接 `d_G` 个并行二分类器。论文在 IEEE 39-bus 上也给出了 `epoch=500, batch=32, lr=0.001`。fileciteturn6file11

## 4. 预测

```bash
python main.py predict \
  --config configs/example_ieee39.yaml \
  --checkpoint runs/ieee39 \
  --data outputs/ieee39/all_cases.npz \
  --index 0
```
输出：
- 机组同步状态预测
- 稳定/失稳判断
- 全部轨迹均值与方差
- `prediction_index_0.npz`

## 5. Note

这个工程实现了原论文的输入定义、检测器结构、深核 + 潜变量 + 线性混合 + 集成机制；但论文没有公开全部 ANDES/PSS/E 建模细节、标签细则和完整超参数，因此这里对两处做了工程化假设：

1. **失步标签**：默认按相对 COI 角超过阈值判定；
2. **Y 对角线提取**：优先尝试 ANDES 现有网络对象；
