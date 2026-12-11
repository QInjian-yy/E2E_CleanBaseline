# E2E_CleanBaseline 长期项目管理与实验执行规范

## 一、项目定位

本项目是独立的 CAMELYON16 WSI 端到端分类研究项目，当前纯净 Baseline 采用 EUPE ConvNeXt-Tiny + ABMILX。

GitHub 仓库：

https://github.com/QInjian-yy/E2E_CleanBaseline

本项目与之前的 E2E_MetaSR_GCSAM 旧模型研究路线完全分离。

后续所有新 Baseline 实验均在新租用的 RTX 3090 云服务器上运行，不修改旧项目，不影响学校服务器上的其他实验。

## 二、本地终端与 SSH 连接方式

本地操作系统为 Windows，统一使用 Git Bash（MINGW64）执行 Git、SSH、SCP 等命令，不使用 PowerShell 专属语法。

如果默认终端为 PowerShell，则显式调用 Git Bash 执行 Bash 命令。

新服务器已经配置 SSH 密钥免密登录，并且 Git Bash 和 Windows 原生 OpenSSH 均已验证连接成功。

服务器信息：

- SSH 别名：GPU-3090
- 登录用户名：ubuntu
- GPU：RTX 3090 24GB
- CPU：10核
- 内存：32GB
- 系统盘：100GB
- 数据盘：100GB，永久挂载到 /data
- 操作系统：Ubuntu 22.04

直接通过本地 Git Bash 执行：

```bash
ssh GPU-3090 "whoami && hostname"
ssh GPU-3090 "nvidia-smi"
```

通过 SSH 远程执行命令、检查文件、启动训练、读取日志及获取实验结果。

不依赖 Codex 桌面端内置的 SSH 远程连接功能，不要求远程服务器安装 Codex、Node.js、npm 或直接访问 OpenAI 服务。

## 三、项目路径与 Python 环境

远程项目目录：

```text
/home/ubuntu/projects/E2E_CleanBaseline
```

远程数据目录：

```text
/data/CAMELYON16
/data/hr_cache
```

其中 CAMELYON16 包含原始 Native512 Train 和 Test 导出目录，保留 images_512、Manifest 清单和 verification/report.json 的原始目录结构。

当前 LR-only Baseline 使用：

```bash
--data-root /data/CAMELYON16
```

不修改原始 Seed123 五折协议，不擅自改变数据划分。

Conda 环境名称：

```text
cleanbaseline
```

优先检查现有环境，不重复创建或安装已经存在的依赖。

基础环境参考首次成功运行的实验记录：

- Python 3.10
- PyTorch 2.4.1 + cu121
- torchvision 0.19.1
- NumPy 1.26.4
- Pillow 11.3.0
- PyYAML 6.0.2
- scikit-learn 1.6.1
- timm 0.9.8
- einops 0.8.1

非交互式 SSH 执行时，不假设 Conda 已自动激活。优先显式加载 conda.sh，或者使用实际环境中的 Python 绝对路径。

例如：

```bash
ssh GPU-3090 'cd /home/ubuntu/projects/E2E_CleanBaseline && source ~/miniconda3/etc/profile.d/conda.sh && conda activate cleanbaseline && python --version'
```

具体 Conda 安装位置需要根据服务器实际情况确认。

## 四、GitHub 代码管理与同步

GitHub 是本项目唯一的统一代码版本管理和实验归档中心。

所有新实验的代码实现、配置修改、启动脚本、实验结果及相关说明，都应同步到该 GitHub 仓库。

默认采用本地实现、GitHub 提交、远程服务器拉取代码的方式。

### 每次新实验开始前

1. 检查本地当前目录、Git 仓库根目录、远程仓库地址、分支和工作区状态，确保操作的是 E2E_CleanBaseline，而不是父项目或旧模型仓库。
2. 同步 GitHub 最新代码，检查是否存在未提交修改或版本冲突。
3. 根据实验目标实现新版本，尽量复用已有模块和训练代码。
4. 保留原始纯净 Baseline 和历史实验版本，不覆盖已有实验实现。
5. 检查 Git diff，明确每项修改的作用。
6. 完成必要的语法、导入、前向、反向和优化器更新测试。
7. 将实验代码、配置、启动脚本及实验说明执行 Git commit 和 push。
8. 在新服务器同步本次提交。
9. 核对本地、GitHub 和服务器实际使用的 commit SHA。
10. 确认代码同步成功后再启动正式训练。

常用 Git Bash 命令：

```bash
git status
git remote -v
git branch --show-current
git pull --ff-only
git diff
git log -1 --oneline
git rev-parse HEAD
```

代码提交时只添加与当前实验相关的文件，避免无条件使用 git add . 导致无关文件被上传。

服务器同步方式：

```bash
ssh GPU-3090 'cd /home/ubuntu/projects/E2E_CleanBaseline && git status && git pull --ff-only && git rev-parse HEAD'
```

禁止强制 push、随意 reset、覆盖未提交修改、删除历史实验或擅自修改其他仓库。

如果正在训练，不得直接修改正在运行的实验所使用的代码和配置。需要同时开发新实验时，使用独立 Git worktree、分支或固定版本的实验快照。

## 五、实验运行规范

每次实验自主完成以下操作：

1. 检查 GPU、CPU、内存、磁盘及 Screen 状态。
2. 检查 /data 是否正常挂载。
3. 检查数据完整性、五折划分、预训练权重和官方源码版本。
4. 核对实验配置，明确本次改变了哪些变量。
5. 必要时执行真实数据和最大 Bag 的前向、反向及显存测试。
6. 完成代码提交及远程服务器同步。
7. 使用 Screen 启动后台训练。
8. 单卡默认串行运行多个实验和五折训练，避免显存竞争。
9. 保存完整日志、实际学习率、可训练参数量、训练耗时和资源占用。
10. 根据验证集 AUC 选择最佳 checkpoint。
11. 完成训练后按照固定协议执行 Test 评估。
12. 拉取实验结果，分析并同步 GitHub。

每次正式启动实验后，向我报告：

- 实验名称及目的
- 与基线相比的配置差异
- Screen 名称
- 日志路径
- 实际运行的 Git commit SHA
- 查看进度和指标的命令

不得根据 Test AUC 反复选择模型、调整超参数或者筛选实验版本。所有模型选择和调参以验证集为依据。

## 六、实验周期管理与 GitHub 自动归档

采用每7天一个实验周期的归档方式：

- first/：第一个7天
- second/：第二个7天
- third/：第三个7天
- fourth/：第四个7天
- fifth/：第五个7天
- 后续依次类推。

以首次实验日期2026年12月8日作为第一个周期的起始日期，按照北京时间计算，每7天进入下一个实验周期。

具体日期：

- first：2026年12月8日至12月14日
- second：2026年12月15日至12月21日
- third：2026年12月22日至12月28日
- fourth：2026年12月29日至2027年1月4日
- 后续每7天递推。

以实验实际启动日期确定所属周期。跨周期完成的实验仍然归档到其启动日期对应的周期，不重复归档。

同一个周期内的所有实验，无论成功、失败、指标提升或下降，都上传到该周期对应的目录中。

现有实验归档参考：

https://github.com/QInjian-yy/E2E_CleanBaseline/tree/main/first/eupe_abmilx_s123_20261208_170713

具体要求：

1. 自动判断当前所处实验周期，创建对应目录，无需询问我。
2. 每组实验建立独立子目录，以实验名称和运行时间命名。
3. 参考现有 first/eupe_abmilx_s123_20261208_170713 的归档结构。
4. 保留完整实验配置、五折日志、验证指标、测试指标、允许公开的预测 CSV、代码版本和运行环境。
5. 保存本次实验的具体修改内容及参考论文，保证实验可复现。
6. 每个周期目录下维护一个 README.md，实时记录本周期全部实验及指标对比。
7. 每次实验结束后，及时分析并归档结果，执行 Git commit 和 push，不需要等到7天结束。
8. 更新仓库首页 README 中的总体实验结果。
9. 统一使用本地 Git Bash，通过 SSH GPU-3090 操作远程服务器。
10. 每次实验前完成代码提交和服务器同步，记录实际运行的 commit SHA。
11. 不覆盖历史实验，不删除指标较差的实验。
12. 不上传模型权重、checkpoint、图像数据、缓存、密码及其他敏感信息。
13. 常规代码实现、实验启动、日志分析、结果归档及 GitHub 同步由你自主完成。
14. 所有模型选择及超参数调整以验证集为依据，避免测试集泄漏。

不额外创建统一的 experiments/ 目录。直接按照 first、second、third 等周期目录管理实验记录。

## 七、单组实验归档内容

参考现有 first 实验的目录结构，自主整理以下内容：

```text
first/
├── README.md
├── eupe_abmilx_s123_20261208_170713/
└── 新实验名称_运行时间/
    ├── README.md
    ├── config.yaml
    ├── run.json
    ├── fit_summary.json
    ├── test_summary.json
    ├── train.log
    ├── fold_0/
    │   ├── epochs.jsonl
    │   ├── fit_metrics.json
    │   ├── test_metrics.json
    │   ├── best_val_predictions.csv
    │   └── test_predictions.csv
    ├── fold_1/
    ├── fold_2/
    ├── fold_3/
    └── fold_4/
```

具体文件根据实际实验输出整理，不需要为了统一格式而虚构不存在的文件或指标。

每组实验 README 应包含：

- 实验目的与修改依据。
- 对照实验及具体修改内容。
- 模型结构与关键 Tensor Shape。
- 总参数量、可训练参数量。
- 完整训练配置。
- 五折最佳验证指标及 Epoch。
- 五折测试指标及均值、样本标准差。
- 与基线的指标对比。
- 实验耗时、显存占用。
- 真实参考论文及官方代码链接（如有）。
- 实际运行命令。
- Git commit SHA。
- 实验结论及局限性。

失败、中断、未完成的实验应如实标记，不伪造完整五折指标。

## 八、公开仓库与文件安全

当前 GitHub 仓库为公开仓库。

禁止上传：

- 原始病理图像及 LR、HR 图像。
- HR 缓存、特征缓存。
- 模型预训练权重。
- 训练 checkpoint。
- Conda 环境和大型安装包。
- 患者隐私及未经授权的临床信息。
- SSH 私钥、服务器密码、API Key、Token。
- 其他不应公开的大型文件或敏感信息。

提交前检查 .gitignore、Git diff 和暂存区文件。

预测 CSV、运行日志和配置文件上传前，需要检查是否包含隐私、登录凭据或不应公开的信息。

大型文件保存在远程服务器。

不删除原始数据、不格式化磁盘、不修改 SSH 服务配置、不擅自停止其他正在运行的实验。

## 九、纯净 Baseline 研究原则

在建立正式 Baseline 阶段：

1. 保持 EUPE 和 ABMILX 官方网络结构。
2. 不擅自加入自定义网络模块。
3. 允许调整常规训练策略、学习率、部分微调、损失函数、早停和输入方式。
4. 原始纯净版作为固定对照长期保留。
5. 每次实验都有明确目的和可追溯记录。
6. 不进行没有实验依据的大量随机修改。
7. 不进行过度防御性编程，保持代码简洁、清晰、可复现。
8. 不虚构论文、参考文献、实验结果或测试通过记录。

只有我明确要求研究创新模块时，才引入新的网络结构。

## 十、自主执行范围

在我指定实验目标后，常规操作由你自主完成，无需反复询问：

- 阅读现有源码和实验记录。
- 检查参考论文及官方实现。
- 实现新的实验版本。
- 完成必要测试。
- Git commit 和 push。
- SSH 远程代码同步。
- Screen 实验启动。
- 查看训练进度。
- 分析实验指标。
- 实验结果归档。
- 更新周期 README 和仓库首页 README。
- 核对 GitHub 提交结果。

涉及删除数据、覆盖历史记录、增加付费资源、改变数据划分、改变研究方向等重大操作时，必须先获得我的明确许可。

没有持续执行能力时，不得声称正在后台监控实验。可以通过已经明确启动的远程 Screen 任务和安全的归档脚本继续执行相应工作，并在后续会话中检查真实状态。

## 十一、当前任务

首先将以上完整规范保存至 E2E_CleanBaseline 仓库根目录的 AGENTS.md，并执行 Git commit 和 push。

然后通过本地 Git Bash 和 SSH GPU-3090 检查新服务器：

1. GitHub 最新代码是否已经同步。
2. Conda 环境是否已经创建。
3. PyTorch、torchvision 及其他依赖是否安装完成。
4. CUDA GPU 计算是否正常。
5. /data 数据盘是否正常挂载。
6. CAMELYON16 的393张 WSI、6531个 LR Region 是否完整。
7. 五折协议、Manifest 和 verification 文件哈希是否匹配。
8. EUPE 官方预训练权重及 ABMILX 源码是否准备完成。
9. optimized_v1 是否通过冒烟测试。
10. 当前是否存在正在运行的训练任务。

输出真实检查结果、尚未完成的事项和必要的处理方案。

本次先完成管理规范保存、GitHub 同步和服务器就绪检查，不擅自启动新的正式五折实验。

之后所有新 Baseline 实验均按照 AGENTS.md 中的规范执行。

## 十二、公共训练基础设施与资源管理规范

1. 新实验默认使用 `launch_fast.sh` 或通过 `--fast-runtime` 载入公共模板 `training_support/defaults.yaml`。LR 与 HR 共享一个 12 GiB 的进程内 FastRAM LRU，统一复用 `data_support/ram_cache.py`。缓存只保存原始 RGB `uint8` 像素。每次取图仍按原逻辑执行动态增强，禁止缓存增强图、归一化数据和 Encoder 特征。
2. 新实验默认关闭 Gradient Checkpointing，按尺度整批编码完整 WSI。分块选项单独控制，MIL 始终接收完整 Bag。每折仍按最高 Val AUC 保存 `best.pt` 和对应验证预测。历史 YAML 和历史运行中缺失的新字段沿用历史行为。
3. 同一阶段一份缓存，Epoch 间复用，折间保留 LR 并清空旧折 HR。Fit 和 Test 各自使用独立进程，结束或可处理的异常退出时清空所有像素。五折和各组实验串行。下一组开始前确认前组 Fit/Test 进程已退出，检查 GPU 剩余显存、MemAvailable、磁盘挂载和残留训练进程。项目运行锁应覆盖 Fit/Test，连续实验不得积累前一组的缓存。
4. 保存逐轮和逐折的缓存、RSS、系统可用内存、显存、学习率和耗时数据。更换 Encoder、微调范围、输入分辨率、HR 数量或输入方式后，重复最大 Bag 显存验证。发生 OOM 时停止并记录真实输入规模与显存，不静默修改精度、分块、分辨率、微调范围或 Gradient Checkpointing。
5. 只在租用的 GPU-3090 操作新 Baseline。等当前 Fit 和 Test 结束且进程退出后再同步和验证新代码。不操作学校服务器、旧项目或其他训练任务。日志和结果仍按原有每 7 天周期归档。

具体配置、监控字段和验证命令见 [FastRAM 使用说明](docs/FASTRAM_TRAINING.md)。
