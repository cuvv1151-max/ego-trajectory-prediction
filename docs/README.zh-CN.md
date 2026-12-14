# 自车轨迹预测与闭环回放

[![CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml)

[English](../README.md) · [实验索引](experiments.md) · [数据与划分](experiment_report.md) · [实验结果](../results/)

给定过去约 **2 秒的 5 帧自车位姿**和周围车辆标注，预测未来 **3 秒的 6 个位置点**。再让模拟自车每隔 0.5 秒重新规划一次，观察它在 6 秒内能否跟上记录轨迹、该起步时起步、该停时保持静止。

- **跨数据集迁移**：仅用 nuScenes 训练残差 MLP，冻结权重和归一化参数后，在 nuPlan Mini 外部评估集的 9,258 个窗口上，平均位移误差相对匀速外推降低 **26.8%**。
- **低速起步**：在 Boston 开发集上，增加起步专用纵向轨迹后，接近静止组的起步达标率从 **0.79% 升至 48.41%**，静止组的误起步率也从 **0.47% 升至 3.92%**。后续实验研究如何减少这种代价。

![Boston 开发集起步回放](../figures/boston.gif)

**Boston 开发集起步案例，种子 17。** 青绿色代表加权起步专家，粉色轮廓代表门控基线，白色为真实轨迹。该片段中两者的 6 秒平均位置误差分别为 **0.56 米和 3.08 米**。这是为展示起步差异选取的单个案例。[下载 MP4](../figures/boston.mp4) · [图例与复现步骤](replay_demo.md)

![四条候选轨迹中，评分最高的轨迹几乎保持静止，实车在三秒内向前移动了约三点五米](../figures/multimodal.png)

*Pittsburgh 开发集，随机种子 17。* 模型给几乎不动的轨迹分配了 63.8% 的权重，排名第三的轨迹反而更接近真实起步。这张图说明了为什么要把“能否生成合适的轨迹”和“能否选中它”分开评估。[查看案例与实验](multimodal.md)

## 方法和模型选择

| 环节 | 具体做法 | 实验依据 |
|---|---|---|
| 运动基线 | 将历史位置变换到当前自车坐标系，以自车前方 40 米、左右各 2 米内最近的车作为候选。用 21 维特征预测匀速外推的修正量 | [源域训练与方向消融](experiment_report.md) |
| 多轨迹预测 | 生成多条候选轨迹，比较地图车道提案、监督排序、行为克隆与 PPO 选择策略 | [候选排序](ranking.md) · [地图融合](route_bank.md) · [PPO](ppo.md) |
| 闭环回放 | 每 0.5 秒更新预测，用 10 Hz 运动学自行车模型执行，纵向跟踪速度目标，横向使用纯追踪控制 | [回放协议](closed_loop.md) |
| 误差诊断 | 分别记录候选覆盖、门控触发、目标速度、请求加速度和实际位移，判断起步失败发生在哪一步 | [瓶颈分析](bottleneck.md) · [预测与控制诊断](history56.md) |

当前闭环参考模型是从[三个策略的集成结果](distill.md)蒸馏得到的单模型。低速多专家方案仍在独立验证前的候选阶段。回放中其他车辆沿记录轨迹移动，不会对模拟自车做出反应。车辆框重叠和道路偏离只能用于比较回放表现，不能证明真实驾驶安全性。

## 实验一：冻结模型能否迁移？

nuScenes Trainval 的 850 个场景按完整场景自定义划分。680 个训练场景提供 20,468 个窗口，170 个场景用于验证。nuPlan Mini 外部评估集来自 11 组按日志名推断的驾驶记录。窗口允许重叠。

| 评估集 | 窗口数 | 匀速外推 ADE / FDE | 冻结残差 MLP ADE / FDE |
|---|---:|---:|---:|
| nuScenes 验证集 | 5,088 | 1.218 / 2.656 m | **0.808 / 1.850 m** |
| nuPlan Mini 外部评估集 | 9,258 | 0.753 / 1.660 m | **0.552 / 1.283 m** |

ADE 为 6 个预测点的平均位置误差，FDE 为最后一个预测点的位置误差。表中模型指标取随机种子 17、37、73 的均值。两套数据的车辆类别和交通状态占比不同，适合同一行内比较。[原始指标](../results/metrics.csv)

后续[有监督域适应](joint.md)使用了 Pittsburgh 标签。顺序微调将 Pittsburgh 测试 ADE 降低 20.19%，但 nuScenes 验证 ADE 上升 31.44%。混合训练将这两个变化控制在下降 16.77% 和上升 2.13%。[Boston 留出日志实验](multicity.md)使用了上游训练已覆盖的城市，不能据此声称实现了完全未见城市泛化。

## 实验二：门控触发后，为什么车还不走？

在 132 次提前触发门控却没有走到 2 米的回放中，首次触发时预测的 1 秒纵向位移中位数只有 **2.3 厘米**。延长门控保持时间或改变控制器前视时间后，接近静止组仍只有 2/252 次达标。[诊断记录](history56.md)

随后加入[起步专用分支](history57.md)，预测起步时间和加速度，再积分得到前向轨迹。[固定速度切换](history59.md)只在起步门控开启时生效。速度低于 0.1 m/s 时采用困难负样本专家，达到该阈值时采用概率加权专家。

| Boston 开发集方案 | 接近静止组达标率 | 缓慢移动组达标率 | 误起步率 | 6 秒平均误差 |
|---|---:|---:|---:|---:|
| [困难负样本](history58.md) | 44.84% | 61.90% | **1.12%** | **1.9881 m** |
| [概率加权](history57.md) | **45.24%** | **79.37%** | 2.24% | 1.9900 m |
| [固定速度切换](history59.md) | 44.44% | **79.37%** | 1.68% | 1.9902 m |

起步与误起步均以 6 秒内相对初始位置的最大位移达到 2 米为准。前两列分别统计 84 个接近静止和 21 个缓慢移动的真实起步片段，误起步率统计 357 个真实静止片段。平均误差覆盖 30 组日志的全部 1,683 个开发片段。

与困难负样本专家相比，固定切换在三个种子的缓慢移动组回放中净增加 11 次达标，同时增加 6 次误起步。三个种子重复使用同一批片段，缓慢移动组只有 21 个不同片段。判定规则已在[第六轮 a 预注册方案](round6_protocol.md)中先行固定。在 50 个 Boston 测试 drive 上，[结果](round6a.md)为“确认”：相比困难负样本，缓慢起步通过率提高 6.35 个百分点（95% 区间 +1.52 到 +12.50），误起步增加 0.36 个百分点（+0.05 到 +0.76），效果约为开发集的三分之一。在 50 个[新加坡 drive](round6b.md) 上再次确认：缓慢起步通过率提高 18.45 个百分点（+10.91 到 +27.01），误起步增加 0.73 个百分点（+0.30 到 +1.21）。蒸馏 student 仍是主系统：与它相比，第 5 轮这一族的回放误差和 overlap 更高（Boston 测试集上高 28 至 29 cm、4.3 个百分点，新加坡高 10.5 cm、0.85 个百分点），换来的是少得多的误起步。[配对统计](../results/history59_pairs.csv) · [全量回放审计](history59.md#verification)

## 快速运行

在仓库根目录使用 Python 3.13。以下命令适用于 Windows CMD，无需下载数据集。

~~~cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m experiments.figures
~~~

最后一条命令使用仓库中的结果表和合成示例，重新生成[跨数据集对比](../figures/model_comparison.png)、[低速失败案例](../figures/failure_cases.png)和[轨迹示意图](../figures/trajectory_prediction.png)。Linux 的 CPU 版 PyTorch 安装说明见 [requirements.txt](../requirements.txt)。

### 复现冻结迁移实验

按数据集条款获取 [nuScenes v1.0-trainval 元数据](https://www.nuscenes.org/nuscenes) 和 [nuPlan v1.1 Mini 日志](https://www.nuscenes.org/nuplan)。把下面的示例路径替换为直接包含 `sample.json` 和 64 个 `.db` 文件的目录。本实验无需相机原图、点云或地图。

~~~cmd
python -m experiments.train "D:\data\v1.0-trainval"
python -m src.datasets.nuplan "D:\data\cache\mini"
python -m experiments.evaluate
~~~

将生成的 `artifacts/metrics.csv` 与[仓库参考表](../results/metrics.csv)对照。脚本会检查指定版本的样本数和源域指标。若要更改数据版本、随机种子或划分，建议使用独立工作副本，避免覆盖原有缓存。后续回放还需要城市日志、地图和模型中间文件，详见[实验索引](experiments.md)。

## 仓库导航

[数据读取、特征和模型](../src/) · [训练与回放脚本](../experiments/) · [配置](../configs/) · [测试](../tests/) · [结果表](../results/) · [图表](../figures/)

代码使用 [MIT 许可证](../LICENSE)。仓库不含原始数据，衍生表格和图片也可能受相应数据集条款约束。
