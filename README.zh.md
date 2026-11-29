# 深度校准神经谱容量（DC-NSC）

用训练无关的代理指标给 Transformer 架构排序，评估对象是 CS5491 提供的 200 个架构面板。仓库包含打分器、冻结的评测脚本、两份结果文件、图和最终报告。

**最终报告：** [`Project_Report.pdf`](Project_Report.pdf)（源文件 [`report.md`](report.md)）。**评分提交的提交号：** 标签 `final`。

[English](README.md) | 简体中文

## 方法概要

NSC 只依赖架构配置：按层累加 Q/K/V、注意力输出以及前馈投影的参考容量（Marchenko–Pastur 近似）。容量随层数线性累加，但多一层的收益并非线性，所以在同等容量下更深的模型实际表现比打分预测的更差（开发集上对数困惑度残差与深度的 Spearman rho = +0.33）。DC-NSC 除掉深度的幂次：

    S(x) = log NSC(x) - gamma * log n_layer,   gamma = 0.2

`gamma` 只在开发集上选取；令 `gamma = 0` 即精确回到原始 NSC，也就是消融版本。打分器只读配置，不读标签文件，也不查架构 ID。

## 结果

| 方法 | dev rho | final rho | dev 同尺寸 tau | final 同尺寸 tau | dev 后悔值 | final 后悔值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 已报告参数量 | 0.728 | 0.742 | 0.133 | 0.276 | 0.694 | 2.455 |
| 参考 FLOPs | 0.968 | 0.965 | 0.622 | 0.330 | 0.958 | 0.885 |
| NSC（消融） | 0.970 | 0.966 | 0.622 | 0.330 | 0.969 | 0.885 |
| DC-NSC（本仓库） | 0.972 | 0.971 | 0.600 | 0.308 | 0.726 | 0.849 |
| 随机选择 | — | — | — | — | 10.563 | 10.059 |

后悔值为四个参数上限（10M/20M/30M/50M）与 k ∈ {1, 3} 共八个设置的均值。

## 运行方式

环境：Python 3.10+；校验、评测与打分器只用标准库，只有重绘图片需要 `matplotlib`。在仓库根目录执行：

```sh
python neural-spectral-capacity/nsc-starter/check_starter.py
python -m unittest discover -s tests
cd neural-spectral-capacity/nsc-starter
python evaluate.py --split development --output ../../results_development.json
python evaluate.py --split final       --output ../../results_final.json
cd ../..
python plot_report_figures.py
python _tools/bootstrap_ci.py
python _tools/check_report_numbers.py
```

预期输出（开发集）：

```text
original_nsc         rho=  0.969745 tau=  0.861414 controlled_tau=  0.622222
student              rho=  0.972397 tau=  0.870303 controlled_tau=  0.600000
reported_parameters  rho=  0.727873 tau=  0.575758 controlled_tau=  0.133333
```

最终集（冻结后只跑一次）：

```text
original_nsc         rho=  0.965941 tau=  0.843232 controlled_tau=  0.329730
student              rho=  0.970813 tau=  0.858182 controlled_tau=  0.308108
reported_parameters  rho=  0.741854 tau=  0.589495 controlled_tau=  0.275676
```

重绘报告 PDF（可选，需要本机有 Edge 或 Chrome）：

```sh
python _tools/build_report_pdf.py
```

`_tools/bootstrap_ci.py` 给出按架构重采样的置信区间（两段区间都跨 0，因此报告把增益描述为"小"而非"显著"）；`_tools/check_report_numbers.py` 从结果文件重算报告表 1 的每一格并核对；`analysis/ceiling.py` 给出噪声底（0.085 / 0.041）与四特征留一校准的精度上限（rho 0.979、后悔值 0.856）；`tests/` 固定打分器与上限分析的行为契约。完整的边界、决策日志（含被否决的备选方案）、对照实验与威胁见 [docs/PROTOCOL.md](docs/PROTOCOL.md)。

## 目录结构

| 路径 | 作用 |
| --- | --- |
| `neural-spectral-capacity/nsc-starter/student_score.py` | 方法本体：`score()`（DC-NSC）与 `ablation()`（gamma = 0） |
| `neural-spectral-capacity/nsc-starter/evaluate.py` | 评测：秩相关、同尺寸配对、带参数上限的 Top-k 选择（200 次定种子平局抽样） |
| `neural-spectral-capacity/nsc-starter/nsc.py` | MP 数值积分、逐层与原始 NSC、资源估计 |
| `neural-spectral-capacity/nsc-starter/data/` | 架构、划分、资源、开发集与最终集标签 |
| `results_development.json`、`results_final.json` | 报告中使用的完整评测输出 |
| `plot_report_figures.py` | 生成 `fig1_ranking.png`、`fig2_selection.png` |
| `report.md`、`Project_Report.pdf` | 报告源文件与提交版 PDF |
| `main.py` | 开发集快速检查：无参数上限池上的 Spearman 与 Top-1/5/10 后悔值 |

## 数据隔离与结论边界

开发集与最终集互不重叠、无共享 ID。所有设计选择（含 `gamma`）只用开发集验证困惑度确定；最终集在打分器冻结后只评测一次，仓库里的 `results_final.json` 就是那一次运行。`main.py` 会拒绝打开 `final_labels.json`。归档每个架构只有一个记录结果，缺少训练种子、token 数、硬件与确切训练版本，因此这里的结论是固定归档上的排序结论，不是种子级显著性结论；最终集是同归档内的架构留出集，不是独立基准。
