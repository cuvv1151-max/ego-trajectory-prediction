# 自车轨迹预测与闭环回放

[![CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)](../requirements.txt)
[![PyTorch 2.15 CPU](https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C)](../requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA44F)](../LICENSE)

[English](../README.md) · [结果总览](#结果总览) · [当前系统](#当前系统) · [确认实验流程](#确认实验流程) · [复现](#复现) · [实验索引](experiments.md) · [变更记录](../CHANGELOG.md)

在 nuScenes 和 nuPlan 上，用过去 **2 秒**的自车历史预测未来 **3 秒**的运动，再让模拟自车按预测行驶 6 秒，每 0.5 秒重新规划一次。项目从轨迹预测出发，逐步发展为一系列**预注册实验**：每个问题都在密封的 drive 上判定，判定规则、代码和模型锁定之后才读取这些数据。

- **跨数据集迁移**：仅用 nuScenes 训练的残差 MLP 冻结权重后，在 nuPlan Mini 的 9,258 个窗口上，位移误差比匀速外推低 **26.8%**。
- **静止起步**：在两个起步专家之间按速度固定切换，在 50 个 Boston 测试 drive 上得到确认，又在不重新训练的情况下于 50 个新加坡 drive 上再次确认。
- **逐种子校准**：重新校准每个种子的基础模型后，50 个密封新加坡 drive 的回放误差降低 **0.248 米**，每个 drive 都有下降。
- **减少接触**：不能离开规划停车点的 MPC 执行器，在最后 70 个未动用的新加坡 drive 上把车框重叠率从 **3.79% 降到 1.97%**，在 100 个密封的 Las Vegas drive 上又从 **7.00% 降到 3.94%**。
- **生成式规划器**：同样配上这个 MPC，扩散规划器在 Las Vegas 没有胜过已确认的规划器，回放误差反而高 **0.151 米**。

![Boston 开发集起步回放](../figures/boston.gif)

**Boston 开发集起步案例，种子 17。** 薄荷绿为概率加权起步专家，粉色为基础门控。该片段中两者的 6 秒平均位置误差分别为 **0.56 米和 3.08 米**。这是为展示起步差异而选取的单个案例。[下载 MP4](../figures/boston.mp4) · [图例说明](replay_demo.md)

## 结果总览

![六次预注册确认实验的森林图，含 95% 区间](../figures/rounds.png)

| 轮次 | 问题 | 密封数据 | 主要结果（95% 区间） | 结论 |
|---|---|---|---|---|
| [6a](round6a.md) | 相比困难负样本专家，固定切换能否找回缓慢移动时的起步？ | 50 个 Boston drive | 到达 2 米 +6.35 个百分点（+1.52 到 +12.50）；误起步 +0.36 个百分点 | **确认** |
| [6b](round6b.md) | 同一规则不重新训练能否迁移到新加坡？ | 50 个新加坡 drive | +18.45 个百分点（+10.91 到 +27.01）；误起步 +0.73 个百分点 | **确认** |
| [6.5](round65.md) | 逐种子校准基础模型能否降低回放误差？ | 50 个新加坡 drive | −0.248 米（−0.264 到 −0.232）；50 个 drive 全部下降 | **确认** |
| [7](round7.md) | 在规划上叠加 PPO 残差能否降低回放误差？ | 70 个新加坡 drive | −0.002 米（−0.012 到 +0.007） | 未确认 |
| [8 C1](round8.md) | 带停车保持规则的 MPC 执行器能否减少车框重叠？ | 最后 70 个新加坡 drive | −1.82 个百分点（−2.10 到 −1.54）；所有护栏指标均通过 | **确认** |
| [8 C3](round8.md) | 校准后的固定切换在回放误差上能否胜过蒸馏 student？ | 最后 70 个新加坡 drive | −0.145 米（−0.190 到 −0.100），但重叠率 +0.58 个百分点，超过 0.5 个百分点的护栏 | 否决 |
| [9 C1](round9.md) | 停车保持 MPC 在 Las Vegas 是否同样减少车框重叠？ | 100 个 Las Vegas drive | −3.06 个百分点（−3.34 到 −2.78）；所有护栏指标均通过 | **确认** |
| [9 C2](round9.md) | 扩散规划器的回放误差能否低于已确认的系统？ | 100 个 Las Vegas drive | +0.151 米（+0.128 到 +0.176）；护栏指标均通过 | 未确认 |

区间是按 drive 配对的 bootstrap（5,000 次抽样），对象是种子 17、37、73 平均后的差值。判定为“确认”需要主要指标的区间越过阈值，**并且**所有护栏指标（误起步、驶出地图、重叠、误差）都不超限。表中数字直接来自 [results/](../results/)。森林图只包含第 6a 至第 8 轮。第 6.5 至第 9 轮还从原始回放输出独立重算了一遍，每一位数字都一致。第 7 轮在开发阶段叫停了一个 MPC 执行器，因为它会把本应停住的车拉离停车点；第 8 轮用停车保持规则解决了这个问题。

## 当前系统

```mermaid
flowchart TB
    obs["观测 2 秒：5 个自车位姿、周围车辆、高精地图"] --> base["基础预测器，逐种子校准（6.5）"]
    base --> gate{"起步门控是否打开？"}
    gate -- "否" --> plan
    gate -- "是，低于 0.1 m/s" --> hard["困难负样本起步专家"]
    gate -- "是，不低于 0.1 m/s" --> weighted["概率加权起步专家"]
    hard --> plan["3 秒规划，6 个位置点"]
    weighted --> plan
    plan --> exec["执行器：停车保持 MPC（R1）或纯追踪（R0）"]
    exec --> sim["10 Hz 运动学自行车模型，每 0.5 秒重新规划"]
    sim -. "下一帧观测" .-> obs
```

三个系统在最后 70 个新加坡 drive（5,377 个片段，三个种子）上的表现如下。此表为描述性统计，预注册的比较只有 R1 对 R0、R0 对 S 两项。

| 系统 | 回放平均误差 | 车框重叠 | 驶出地图 | 与前车首次接触 | 回放耗时 |
|---|---:|---:|---:|---:|---:|
| **S** · 蒸馏 student，从[三策略教师](distill.md)学到的单一策略 | 1.806 米 | 3.21% | 10.28% | 1.78% | 0.9× |
| **R0** · 校准后的固定切换，纯追踪跟踪器 | **1.661 米** | 3.79% | 7.30% | 2.10% | 1.0× |
| **R1** · R0 的规划器加[停车保持 MPC](../src/models/mpc_hold.py)（候选 H2） | 1.677 米 | **1.97%** | **4.51%** | **0.55%** | 7.1× |

减少接触方面，R1 是经过确认的选择，先在新加坡，后在 [Las Vegas](round9.md)。R0 的回放误差低于 student，但预注册比较因重叠护栏未通过，所以**蒸馏 student 仍是参考策略**。停车保持 MPC 在规划要求停车时让车保持静止，并且在接触代价中忽略比自车更快的前车。[得分表](../results/round8_confirm_scores.csv) · [接触统计](../results/round8_confirm_contacts.csv)

## 确认实验流程

```mermaid
flowchart TB
    subgraph before["在密封数据评分之前固定"]
        direction LR
        plan["方案<br/>docs/roundN_plan.md"] --> dev["开发<br/>只用开发集 drive"] --> sel["选择记录<br/>results/roundN_selection.json"] --> lock["锁定<br/>方案、代码、模型、<br/>地图和环境的哈希"]
    end
    subgraph after["在密封数据上只运行一次"]
        direction LR
        ingest["读取数据<br/>没有公开锁文件则拒绝运行"] --> replay["三个种子回放<br/>任何不一致都拒绝运行"] --> report["报告<br/>判定规则只应用一次"] --> check["独立重算"]
    end
    before --> after
```

每一步都会留下提交记录，因此只凭 git 历史就能检查顺序：

~~~bash
python -m experiments.verify_locks
~~~

它逐轮检查方案、选择记录、锁文件、数据读取和判定结果是否按上述顺序提交（第 6b 轮按其方案在锁定前读取数据，但锁定后才评分），并核对每个锁文件中 78 到 99 个代码文件和方案文本的哈希是否与锁定时提交的文件一致。整个过程不需要任何数据。如果之后有人修改了已确认轮次依赖的代码，测试也会失败。[详细说明](reproduce.md#1-data-free-audit)

## 背景

### 从预测到回放

| 环节 | 具体做法 | 依据 |
|---|---|---|
| 预测 | 5 个历史位姿、实际时间间隔和候选前车组成 21 维特征，NumPy MLP 预测对 6 个匀速外推点的修正量 | [模型与划分](experiment_report.md) |
| 生成与排序 | PyTorch 解码器生成多条候选轨迹，比较地图车道提案、监督排序、行为克隆和 PPO 选择 | [候选排序](ranking.md) · [地图提案](route_bank.md) · [PPO](ppo.md) |
| 执行 | 每 0.5 秒重新规划，10 Hz 运动学自行车模型用速度控制器加纯追踪转向（或 MPC）执行规划，其他车辆沿记录轨迹行驶 | [回放协议](closed_loop.md) |
| 诊断 | 在种子 17、37、73 上比较候选覆盖、选中轨迹、控制指令和模拟运动 | [瓶颈分析](bottleneck.md) · [预测与控制](history56.md) |

![四条候选轨迹中，评分最高的轨迹几乎保持静止，实车三秒内前进约三点五米](../figures/multimodal.png)

*Pittsburgh 开发集，种子 17。* 模型把 63.8% 的权重给了几乎不动的轨迹，排名第三的轨迹反而贴近真实起步。能否生成合适的轨迹和能否选中它是两个不同的问题。[查看四条候选](multimodal.md)

### 冻结模型能否跨数据集迁移？

源模型使用 680 个 nuScenes Trainval 场景中的 20,468 个训练窗口，自定义划分保留 170 个完整场景。nuPlan Mini 外部评估覆盖 11 组按日志名推断的驾驶记录。窗口允许重叠。

| 评估集 | 窗口数 | 匀速外推 ADE / FDE | 冻结残差 MLP ADE / FDE |
|---|---:|---:|---:|
| nuScenes 验证集 | 5,088 | 1.218 / 2.656 m | **0.808 / 1.850 m** |
| nuPlan Mini 外部评估 | 9,258 | 0.753 / 1.660 m | **0.552 / 1.283 m** |

ADE 为 6 个预测点的平均位置误差，FDE 为最后一个点的误差，取三个种子的均值。两套数据的交通构成和车辆类别不同，请在同一行内比较。[逐种子结果](../results/metrics.csv)

后续[有监督域适应](joint.md)使用了 Pittsburgh 标签：顺序微调使 Pittsburgh 测试 ADE 降低 20.19%，但 nuScenes 验证 ADE 上升 31.44%；混合训练的对应变化是 −16.77% 和 +2.13%。[多城市实验](multicity.md)留出了 Boston 的 drive，但 Boston 在上游训练中已经出现过。

### 为什么停着的车不走？

在 Boston 开发集上，起步门控经常打开，车却几乎不动。在 132 次提前触发的失败中，一秒后的预测位移中位数只有 **2.3 厘米**。[诊断记录](history56.md)

[起步专家](history57.md)预测何时起步、加速度多大，再积分为前进轨迹。[固定切换](history59.md)在门控打开时，速度低于 0.1 m/s 用困难负样本专家，达到该速度用概率加权专家。

| Boston 开发集方案 | 接近静止 | 缓慢移动 | 误起步 | 6 秒平均误差 |
|---|---:|---:|---:|---:|
| [困难负样本](history58.md) | 44.84% | 61.90% | **1.12%** | **1.9881 m** |
| [概率加权](history57.md) | **45.24%** | **79.37%** | 2.24% | 1.9900 m |
| [固定切换](history59.md) | 44.44% | **79.37%** | 1.68% | 1.9902 m |

起步率统计 84 个接近静止、21 个缓慢移动的真实起步片段中到达 2 米的比例，误起步统计 357 个真实静止片段中出现同样位移的比例，平均误差覆盖 30 个 drive 的全部 1,683 个片段。这张表选出了固定切换，第 6a、6b 轮再在密封数据上检验它。

## 复现

### 无需数据的检查

在仓库根目录使用 Python 3.13。以下为 Windows CMD 命令；仅有 CPU 的 Linux 请先按 [requirements.txt](../requirements.txt) 的说明安装 PyTorch。

~~~cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m experiments.figures
python -m experiments.plot_rounds
python -m experiments.verify_locks
~~~

依次为：与 CI 相同的无数据测试；用仓库内结果表重绘迁移和失败案例图；从确认实验结果表重绘 `figures/rounds.png`；检查每轮确认实验的提交顺序和哈希。[CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml) 在每次推送和 PR 时用 Ubuntu、Python 3.13 和 CPU 版 PyTorch 运行测试，不需要日志、地图、权重或 GPU。

### 复现冻结迁移实验

按数据集条款获取 [nuScenes v1.0-trainval 元数据](https://www.nuscenes.org/nuscenes)和 [nuPlan v1.1 Mini](https://www.nuscenes.org/nuplan)。传入直接包含 `sample.json` 的目录和包含 64 个 Mini `.db` 文件的目录。本实验不需要相机、激光雷达或地图。

~~~cmd
python -m experiments.train "D:\data\v1.0-trainval"
python -m src.datasets.nuplan "D:\data\cache\mini"
python -m experiments.evaluate
~~~

将生成的 `artifacts/metrics.csv` 与[参考表](../results/metrics.csv)对照。脚本会检查当前版本的样本数和源域指标。

### 回放链与确认实验

回放实验需要 nuPlan v1.1 Train 的 Pittsburgh（30.6 GB）、Boston（38.2 GB）、新加坡（35.0 GB）压缩包和三张地图。脚本直接读取 zip，无需解压。**[docs/reproduce.md](reproduce.md)**（英文）列出了锁定的环境版本、目录结构、CMD 和 Bash 的路径变量、各阶段顺序，以及第 6a 至第 8 轮的完整命令。准备好 Boston 缓存后，也可以[用 YAML](start_cli.md) 训练和回放起步专家：

~~~cmd
python train.py --config configs/start_expert.yaml
python evaluate.py --config configs/boston.yaml --map "E:\nuplan\maps\us-ma-boston\9.12.1817\map.gpkg"
~~~

## 局限

- **非反应式回放**：其他车辆沿记录轨迹行驶，不会对自车做出反应。车框重叠和首次接触是模拟指标，不区分责任，也不等于真实碰撞。
- **标注输入**：轨迹和地图都是真值，没有模拟感知误差。
- **种子共享片段**：三个种子回放同一批片段，区间对 drive 重采样，而不是对种子重采样。
- **数据已用完**：新加坡的 340 个 drive 和 Las Vegas 的 110 个 drive 都已用作开发、接入检查或密封测试。新的确认实验需要从未被任何步骤接触过的 drive。Las Vegas 划分中还有 459 个保留 drive 没有打开。
- **计算开销**：停车保持 MPC 的回放耗时约为纯追踪的 7 倍。
- **自定义划分**：所有划分都在 nuPlan Train 和 Mini 内自行定义，数字不能与 nuPlan 官方规划基准直接比较。

## 项目状态与后续方向

**v1.0（2026 年 12 月）已收尾。** 新加坡的全部 drive 都已使用，五轮确认实验都已报告，锁文件审计全部通过。变更记录见 [CHANGELOG](../CHANGELOG.md)。以下方向都需要新的方案和锁定：

- **反应式交通**：让其他车辆对自车做出反应（例如用跟车模型），并加入区分责任的接触指标，这样重叠减少才能解读为驾驶更安全。
- **更快的 MPC**：把停车保持 MPC 的回放耗时降到接近纯追踪的水平，再确认其效果仍然成立。
- **新的密封数据**：再做确认实验需要从未被任何步骤接触过的 drive。Las Vegas 划分中保留了 459 个。

新工作写在新模块里。被锁文件记录哈希的文件保持不变，其中的代码一旦被修改，测试就会失败。

[v2 计划](v2_plan.md)的检验已在[第 9 轮](round9.md)完成：在 100 个密封的 Las Vegas drive 上，停车保持 MPC 再次得到确认；扩散规划器没有得到确认，它主要输在实车匀速行驶的片段。

## 仓库导航

| 路径 | 内容 |
|---|---|
| [src/](../src/) | `datasets` 日志读取 · `features` 运动、地图、交通和起步特征 · `models` 预测器、起步专家、PPO、MPC · `simulation` 执行器与回放 · `evaluation` 指标 · `training` 和 `visualization` 供 YAML 命令行使用 |
| [experiments/](../experiments/) | 177 个脚本，每项研究一个或多个：数据准备、训练、回放、锁定和报告 |
| [configs/](../configs/) | 默认配置、起步专家、Boston 回放和新加坡方案的 YAML |
| [tests/](../tests/) | 65 个无数据测试模块，由 CI 运行 |
| [docs/](experiments.md) | 60 多篇报告、方案和协议，索引见[实验索引](experiments.md) |
| [results/](../results/) · [figures/](../figures/) | 参考结果表、锁文件和图表 |

## 致谢与许可

实验使用了 [nuScenes](https://www.nuscenes.org/nuscenes)（Caesar 等，CVPR 2020）和 [nuPlan](https://www.nuscenes.org/nuplan)（Caesar 等，arXiv:2106.11810）。仓库不包含原始数据，数据集按各自条款分发，这些条款也可能适用于本仓库中的衍生表格和图片。代码使用 [MIT 许可证](../LICENSE)。
