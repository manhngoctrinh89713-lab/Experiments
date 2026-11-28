# SkillDiff × PASTA · MedCalc-Bench

默认使用 Qwen3-8B。按固定随机种子从 SR-Agents 的 55 个 MedCalc-Bench skill 中选 15 个，使用它们的全部 300 题做正式测试。剩余 40 个 skill 用于 PASTA 校准。三组共用正式测试题、解码设置和评分器。

1. **Drafts**。每份 gold skill 以名称作为主题，按原文词数设定目标长度，独立采样 10 份技能草稿。生成器只收到主题和目标长度。
2. **LLM-as-Judge**。原文分条后，判定每条在各草稿中属于 `SAME`、`DIFF` 或 `ABSENT`。正文中 `SAME` 次数为零的列表项、段落、代码块和表格构成干预目标。
3. **评测**。依次跑 `original`（原始技能）、`focus`（原文加 `[FOCUS]` 和原项目的引导语）、`pasta`（以原文条目的 token 位置做内部干预）。三组走 SR-Agents 的 MedCalc prompt builder 与评分器，单次生成，输入使用 gold skill 文本。SR-Agents 的可执行计算器工具不接入这次评测。

`PASTA/` 是官方仓库，`SR-Agents/` 提供题目、gold skill 原文、提示和评分代码。`attention.py` 在 Transformers 5.5 的 eager self-attention 中实现 PASTA 论文公式 (2)。它按原文偏移定位 token，对选中注意力头的相应 key logits 加 `-log(alpha)`，同一 token 只加一次。三组使用同一 eager 路径。 [PASTA 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/b99d6cc40b05809c3d84b57a165448cd-Paper-Conference.pdf)

## 在 4090 上运行

在 `experiment` 目录中使用 Python 3.12 或 3.13 的虚拟环境。先按 PyTorch 官网为实际系统安装 CUDA 版 PyTorch，然后装其余依赖。默认 BF16，模型首次运行时从 Hugging Face 下载。 [PyTorch 安装](https://pytorch.org/get-started/locally/) · [Qwen3-8B 模型](https://huggingface.co/Qwen/Qwen3-8B)

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip install -r requirements.txt
python run.py plan
python run.py all
```

`all` 按顺序运行 `drafts`、`judge`、`evaluate`，也可以把 `all` 换成阶段名分别执行。草稿生成和覆盖判定处理全部 55 个 skill。正式评测默认使用贪心解码，每题最多 512 个输出 token。`--revision` 可固定 Hugging Face 模型提交。

### 按 PASTA 论文的单任务方案选头

MedCalc-Bench 作为一个任务，计算器 skill 用于划分数据。使用论文 §5.3、表 5 的 task-specific top-k 方法，校准全程使用贪心解码，`--alpha` 默认为 `0.01`。 [PASTA 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/b99d6cc40b05809c3d84b57a165448cd-Paper-Conference.pdf)

1. 从 40 个校准 skill 各取 5 题，共 200 题做 profiling。每次只干预一个注意力头，遍历全部层和头，用 MedCalc-Bench 正确题数排序。同分时按层号、头号升序排列。
2. 用每个校准 skill 剩余的 15 题组成 600 题验证集，分别评估排名前 50、100、150 个头一起干预的表现。选准确率最高的配置，同分取头数较少的配置。没有干预目标的题仍计入准确率，贪心输出在各配置之间复用。
3. 固定头配置，对 15 个正式测试 skill 的 300 道题跑三组。测试题与校准题在 skill 层面隔离。

Qwen3-8B 有 1,152 个注意力头。按所有题都有干预目标计算，校准最多需要 230,400 次逐头生成及 1,800 次 top-k 验证生成，正式评测另需 900 次。校准按头和验证配置保存检查点。 [Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)

默认用本地 Qwen3-8B 生成草稿、校准并答题。草稿覆盖裁判使用 DeepSeek 官方 API 的 `deepseek-flash`，关闭 thinking，temperature 为 0。脚本从当前进程继承的用户环境变量读取 `DEEPSEEK_API_KEY`，默认端点为 `https://api.deepseek.com`。在 Windows 上更新用户变量后，从新的终端启动脚本。在租用的远程机器运行时，需要在远程进程环境配置同名变量。发送给裁判的内容是技能条目与草稿，MedCalc 题目和最终评分在本地处理。 [DeepSeek 模型与端点](https://api-docs.deepseek.com/quick_start/pricing/) · [Thinking 开关](https://api-docs.deepseek.com/guides/thinking_mode/)

`--draft-model` 和 `--judge-model` 仍可指定其他 OpenAI-compatible API 模型。其他模型使用 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。

## 输出

- `selection.json` 保存正式测试、逐头 profiling 和 top-k 验证的题目及 skill ID。
- `skills/<skill_id>/` 保存 10 份草稿、10 份判定、覆盖计数和 `[FOCUS]` 版本。
- `evaluation/calibration.json` 保存校准题、逐头排名、top-k 验证分数和最终头配置。
- `evaluation/predictions/` 保存三组逐题答案、正确性、干预 token 数和耗时。
- `evaluation/summary.json` 汇总准确率、百分点差、输出触顶题数和各组耗时。

使用相同参数和输出目录重跑会接着做。更改评测配置或样本时，用新的 `--out`。如果进程被强制结束，确认 `.run.lock` 里的 PID 已退出后即可移除该锁并续跑。
