# 神经谱容量（NSC）评估里程碑

用神经谱容量（Neural Spectral Capacity, NSC）与已报告的参数量作为 Transformer 验证困惑度代理指标的训练无关对比。本里程碑只报告开发集（development split）上的结果。

[English](README.md) | 简体中文

## 结果速览

| 代理指标 | 与 `valid_ppl` 的 Spearman rho（开发集，n=100） | NSC 的 Top-1 / 5 / 10 后悔值 |
| --- | ---: | ---: |
| 已报告的参数总量 | 0.7279 | — |
| `original_nsc` | **0.9697** | **0.0000 / 0.0000 / 0.0000** |

![Ranking Comparison](ranking_comparison.png)

*图 1.* 验证困惑度对已报告参数总量（左）与 `original_nsc`（右，对数横轴）的散点图。右侧最小二乘趋势线对 `log(NSC)` 拟合。可用 `python plot_results.py` 重新生成；详细论述见 [`milestone_report.md`](milestone_report.md)。

## 环境

- Python 3.10 或更高版本
- 校验脚本与实验只依赖标准库，无需安装步骤
- 仅在重绘 `ranking_comparison.png` 时需要 `matplotlib`

## 目录结构

| 路径 | 作用 |
| --- | --- |
| `neural-spectral-capacity/nsc-starter/check_starter.py` | 校验 Marchenko–Pastur 恒等式、数值收敛、重排不变性、排序与选择辅助函数、200 个配置的划分，以及数据哈希。 |
| `main.py` | 开发集排序实验：Spearman 相关性与 Top-k 后悔值。 |
| `plot_results.py` | 绘制左右两栏「参数量 vs NSC」散点图，输出 `ranking_comparison.png`，需要 `matplotlib`。 |
| `ranking_comparison.png` | 图 1：开发集困惑度对两种代理指标的对比。 |
| `neural-spectral-capacity/nsc-starter/data/` | 架构、划分、资源与开发集标签。实验只读取 `valid_ppl`。 |

`milestone_report.md` 是英文里程碑报告，本文件是其中文说明文档。

## 运行方式

以下命令均以项目根目录为起始目录。

### 1. 校验数学实现与数据

```sh
python neural-spectral-capacity/nsc-starter/check_starter.py
```

也可以先进入 `neural-spectral-capacity/nsc-starter/`，再执行 `python check_starter.py`。

预期输出的开头为：

```text
PASS: MP identities/convergence, reorder controls, resource arithmetic,
rank ties, selection, 200 configurations, split separation and data hashes.
```

### 2. 运行开发集实验

```sh
python main.py
```

预期输出包含：

```text
NSC vs PPL Spearman rho: 0.9697
resource total vs PPL Spearman rho: 0.7279
```

两个数值都与公开的开发集参考值一致（`NSC rho minus expected: 0.0000`、`resource rho minus expected: 0.0000`）。在完整的开发集池上，NSC 的 Top-1、Top-5、Top-10 后悔值均为 `0.0000`。

### 3. 重绘插图（可选）

```sh
python plot_results.py
```

该命令会在当前工作目录重写 `ranking_comparison.png`。它复用 `main.py` 中的 `load_development_panel()`，因此读取的仍是同一批开发集样本，不会触碰任何留出标签文件。

## 数据隔离

开发集与最终集（final split）的配置互不重叠。`main.py` 只加载 `development_labels.json` 并使用其中的 `valid_ppl`；它会拒绝打开 `final_labels.json`，也会拒绝任何文件名中含 `test_ppl` 的路径。本里程碑不使用最终集标签。
