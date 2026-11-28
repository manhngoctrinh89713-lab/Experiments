# SkillDiff × PASTA · MedCalc-Bench

默认使用 `Qwen/Qwen3-8B-Base`。按固定随机种子从 SR-Agents 的 55 个 MedCalc-Bench skill 中选 15 个，使用它们的全部 300 题做正式测试。三组共用测试题、模型、解码设置和评分器。

1. **Drafts**。每份 gold skill 以名称作为主题，按原文词数设定目标长度，独立采样 10 份技能草稿。生成器只收到主题和目标长度。
2. **LLM-as-Judge**。原文分条后，判定每条在各草稿中属于 `SAME`、`DIFF` 或 `ABSENT`。正文中 `SAME` 次数为零的列表项、段落、代码块和表格构成干预目标。
3. **评测**。依次跑 `original`（原始技能）、`focus`（原文加 `[FOCUS]` 和原项目的引导语）、`pasta`（以原文条目的 token 位置做内部干预）。三组走 SR-Agents 的 MedCalc prompt builder 与评分器，单次生成，输入使用 gold skill 文本。SR-Agents 的可执行计算器工具不接入这次评测。

`PASTA/` 是官方仓库，`SR-Agents/` 提供题目、gold skill 原文、提示和评分代码。`attention.py` 在 Transformers 5.5 的 eager self-attention 中实现 PASTA 论文公式 (2)。它按原文偏移定位 token，对选中注意力头的相应 key logits 加 `-log(alpha)`，同一 token 只加一次。三组使用同一 eager 路径。 [PASTA 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/b99d6cc40b05809c3d84b57a165448cd-Paper-Conference.pdf)

## 在 4090 上运行

在 `experiment` 目录中使用 Python 3.12 或 3.13 的虚拟环境。先按 PyTorch 官网为实际系统安装 CUDA 版 PyTorch，然后装其余依赖。默认 BF16，模型首次运行时从 Hugging Face 下载。 [PyTorch 安装](https://pytorch.org/get-started/locally/) · [Qwen3-8B-Base 模型](https://huggingface.co/Qwen/Qwen3-8B-Base)

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip install -r requirements.txt
python run.py plan
python run.py all
```

`all` 按顺序运行 `drafts`、`judge`、`evaluate`，也可以把 `all` 换成阶段名分别执行。草稿生成和覆盖判定处理测试所用的 15 个 skill，共 150 份草稿。正式评测默认使用贪心解码，每题最多 512 个输出 token，共 900 次生成。`--revision` 可固定 Hugging Face 模型提交。

### 固定使用 SEKA 发布的头配置

`pasta` 组直接加载 SEKA 仓库为 `Qwen3-8B-Base` 发布的 PASTA JSON，使用其中全部 500 个头。评测直接从 300 道测试题开始。`--alpha` 默认为 `0.01`，`--head-config` 可指定其他固定配置。配置原样保存在 `configs/seka/Qwen3-8B-Base.json`，许可证随文件保存。 [固定版本的配置原件](https://github.com/waylonli/SEKA/blob/aab9cfed80dc012fb9e83f8bdefb8675c33f40e7/pastalib/config/Qwen3-8B-Base.json) · [SEKA 论文附录 H](https://openreview.net/pdf/61b1d6aa10b647458c65499b860d5a264e38c178.pdf)

默认用本地 Qwen3-8B-Base 生成草稿并答题。草稿覆盖裁判使用 DeepSeek 官方 API 的 `deepseek-flash`，关闭 thinking，temperature 为 0。脚本从当前进程继承的用户环境变量读取 `DEEPSEEK_API_KEY`，默认端点为 `https://api.deepseek.com`。在 Windows 上更新用户变量后，从新的终端启动脚本。在租用的远程机器运行时，需要在远程进程环境配置同名变量。发送给裁判的内容是技能条目与草稿，MedCalc 题目和最终评分在本地处理。 [DeepSeek 模型与端点](https://api-docs.deepseek.com/quick_start/pricing/) · [Thinking 开关](https://api-docs.deepseek.com/guides/thinking_mode/)

`--draft-model` 和 `--judge-model` 仍可指定其他 OpenAI-compatible API 模型。其他模型使用 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。

## 输出

- `selection.json` 保存正式测试题及 skill ID。
- `skills/<skill_id>/` 保存 10 份草稿、10 份判定、覆盖计数和 `[FOCUS]` 版本。
- `evaluation/heads.json` 保存实际使用的头配置，`evaluation/settings.json` 记录其内容指纹。
- `evaluation/predictions/` 保存三组逐题答案、正确性、干预 token 数和耗时。
- `evaluation/summary.json` 汇总准确率、百分点差、输出触顶题数和各组耗时。

默认输出目录是 `runs/medcalc-15x20-seka`。使用相同参数和输出目录重跑会接着做。更改评测配置或样本时，用新的 `--out`。如果进程被强制结束，确认 `.run.lock` 里的 PID 已退出后即可移除该锁并续跑。
