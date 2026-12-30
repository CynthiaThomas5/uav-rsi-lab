# 航拍跟踪器能否从自己的回放中学会更新速度

一个用 Python 和 NumPy 实现的最小自我改进实验。以公开航拍标注构造稀疏目标关联任务，验证已有策略能否通过反复推演、学习并重新参与推演来提升跟踪表现。所有训练在 CPU 上运行，无需大模型、API 密钥、GPU 或实机。

**先看结论。** 同域留出集加 10% 中心扰动时，六轮闭环从 51.53% 提升到 57.70%。同预算固定首轮反馈为 57.76%，只训练一轮为 57.68%。网络学会了有用的决策，持续刷新反馈的额外收益未得到证实。该实验属于有外部标注核验的有限策略迭代，不能证明开放式递归进化。

## 快速复核

从仓库根目录运行。下文的 python 指 Python 3.12，在 macOS/Linux 上可替换成 python3。Windows 上可使用 py -3.12。避免带 -O 运行，否则会跳过 assert 检查。

```bash
python audit.py
```

这一步只用标准库。它从 [逐轮日志](reference/iterations.csv) 和 [各来源得分](reference/group_scores.csv) 独立核查继承关系、接纳规则和汇总结果。仅复核记录，不能代替重跑。

## 完整复现

```bash
git clone https://github.com/CynthiaThomas5/uav-rsi-lab.git
cd uav-rsi-lab
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell 改用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py
```

如果不方便激活环境，直接用 .venv/bin/python 或 .venv\Scripts\python.exe 运行最后两条命令。唯一的 Python 包依赖是 NumPy 2.3.5。脚本先运行单元测试，用 curl 下载一次约 51 MiB 的标注，检查 SHA-256，然后从头提取样本、训练、评估和分析。输出到 runs/，参考记录在 reference/，再次运行请用 --out runs2 保留前次输出。无须下载图像。

如网络受限，可从[固定版标注](https://huggingface.co/datasets/shawnliang0420/AerialMind/resolve/2ef80b52bf16d4125b2327c60bf062e854957a15/labels_with_ids.zip)或作者的[官方入口](https://github.com/shawnliang420/AerialMind)获取同一文件，原样放在 data/labels_with_ids.zip，再运行上面的命令。不要解压。数据请遵守原发布方条款。未分发源标注、图像或他人代码。

在 macOS ARM64、Python 3.12 和 NumPy 2.3.5 上运行。不同数学库的浮点差异可能改变接近并列的动作或验证接纳，故保留每组整数计数，并报告与参考准确率的最大差值。只核对给定模型的得分，可在提取数据后将 reference/models.npz、split.json 和 fixed_valid.json 复制到单独目录复评。

| 命令 | 功能 |
| --- | --- |
| python -m unittest -v | 不下载数据，使用手造的小场景检查因果性、回报、梯度和回退 |
| python dataset.py | 读取和检查标注，按来源分组，写入 data/ |
| python train.py --out runs | 只读 train 和 valid，生成六组对照的继承记录和网络参数 |
| python evaluate.py --out runs | 锁定参数后评估测试和迁移条件，写汇总、片段和配对差值 |
| python probe.py --out runs | 对同一批状态更换续跑教师，复查两个方向相反的片段 |
| python audit.py runs | 对重跑的日志与得分做一致性检查 |

## 优化对象和闭环

[比较方案](protocol.md)与数据和训练脚本在第一次正式留出评估前写入提交 884253f。这里是自定义的简化任务，未复现 AerialMind 的语言指代、像素检测或官方指标。来源为 Chen 等的 [AerialMind](https://arxiv.org/abs/2511.21053)，标注来自[数据页](https://huggingface.co/datasets/shawnliang0420/AerialMind)，修订号和摘要见 [dataset.py](dataset.py)。

1. 对每个片段给定三次同一目标的带噪历史框。后六个时刻只有被打乱的候选框，均含目标，间隔 12 帧。中心用图像宽高归一化，独立高斯噪声的标准差分别是框宽、高乘以噪声系数。身份只用于样本构造和事后核验。预测中心与当前候选按归一化欧氏距离相配，错误会进入下一步，不注入真框纠错。
2. [tracker.py](tracker.py) 中的 choose 只接收当前及上一框、旧速度和权重。12→24→12→4 的两隐层 tanh 网络以 664 个参数给四种速度更新打分。动作 0 用最新位移，1 取新旧均值，2 保留旧速度，3 将预测速度归零。归零是图像坐标预测规则，不是飞行命令。初始输出并列，取 0。
3. feedback 从当前策略实际到达的每个状态试四种动作。走完第一步后，教师继续最多两步。每条分支以这段时间的 ID 命中比例作为回报。训练目标为该动作回报减四动作均值，均方损失，手写反向传播和 Adam。测试时没有分支推演、标签或后续观测。
4. [train.py](train.py) 中候选继承父代参数，优化器状态重置。每轮 3 遍、批量 256、学习率 0.003。验证命中数严格增加才接纳。失败时父代不动，下一轮改变批次顺序。full 用接纳后的网络生成下一轮状态和续跑反馈。试验记录包括 5 个初始化与洗牌种子，6 轮，6 个分支。归档文件包括完整闭环的初始化、候选、每轮保留参数，以及其他分支的最终模型。
5. [evaluate.py](evaluate.py) 只读锁定的网络。段内命中率按六次决策计，all_six 要求六次都对。区间先在同一来源组内平均五个种子，再对来源组配对重采样一万次，取 2.5% 与 97.5% 分位。它不覆盖重新抽训练集或换噪声的变异。

## 哪一环起作用

| 方法 | 生成状态 | 续跑教师 | 同域命中率 |
| --- | --- | --- | ---: |
| last | 最新位移 | 无训练 | 51.53% |
| half | 速度均值 | 无训练 | 56.08% |
| keep | 保留速度 | 无训练 | 51.60% |
| stop | 位置不动 | 无训练 | 54.35% |
| full | 当前 | 当前 | 57.70% |
| fixed | 初始 | 初始 | 57.76% |
| actor | 当前 | 初始 | 57.59% |
| teacher | 初始 | 当前 | 57.68% |
| one_step | 当前 | 无续跑 | 57.92% |
| shuffled | 当前 | 当前，打乱每行回报 | 54.45% |

四个主分支都重新生成相同数量的推演，fixed 的每轮反馈内容不变。one_step 省去续跑，计算量更小。固定动作由验证集选中的是 stop，事后测试得分最高的则是 half。无扰动时 full 低于 last。跨来源时 full 低于 half。见 [汇总表](reference/summary.csv)、[配对比较](reference/contrasts.csv) 和 [来源划分](reference/split.json)。

**教师检验。** 让初代与末代分别给相同的初始策略状态续跑，将得到的两组回报交给初始参数、数据顺序和预算完全相同的学生。只训练一次，不用验证集择优。student_initial 为 57.68%，student_full 为 57.52%。[教师差异统计](reference/teacher_probe.csv)区分回报数值发生变化、最优动作集合发生变化、两集合完全不相交三件事。

**逐轮追踪。** 在 iterations.csv 中筛选 full 与种子 29。第 2 轮验证从 2309 降为 2269，第 3 轮的 parent 和 returns 与第 2 轮相同，但新提案得到 2328 并被保留。parent、actor、teacher、states、returns、proposal、selected 均为浮点数组字节的短摘要，便于对照版本。模型数组读取可用 train.get_model(bundle, '29_round_3')，bundle 为 np.load('reference/models.npz', allow_pickle=False)。

**反例。** [种子 7 的片段记录](reference/trace_seed7.csv)中，片段从 0 编号，actions 为六个动作编号，hits 为逐步正误。同一来源的 192 和 239 都连续选择 3，前者六次都对，后者六次都错。见 [首步距离](reference/cases.csv)。这些是看过结果后选择的案例，不能用于估计发生频率。

## 研究脉络和边界

分支推演借鉴 [Lagoudakis 与 Parr 的策略迭代](https://ijcai.org/proceedings/2003/226) 和 [Expert Iteration](https://arxiv.org/abs/1705.08439)。统一学生检验受 [Waiting for Gödel](https://arxiv.org/abs/2612.06167) 的同目标比较启发。这里的动作、状态、验证器和训练代码固定，教师通过生成后续动作参与构造训练信号。对数据切分、固定反馈和单步消融的所有解释都受任务简化限制。没有使用实机、人为遮挡标签、图像外观或在线学习。生成式 AI 参与了代码、试验设计与文档起草。
