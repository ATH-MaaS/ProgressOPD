# ProgressOPD

[English](README.md)

**Δ-OPD** 根据多模态智能体每轮交互的进展调整蒸馏信号。学生模型自行生成完整轨迹，教师模型在学生访问的状态上为候选词打分。**标准 OPD 基线**使用相同的数据、工具和交互预算。推理时只需学生模型。

![ProgressOPD rollout progress comparison](progressopd.gif)

## 方法

[标准 OPD](scripts/train_opd.sh) 在学生生成的每个位置上，对学生概率最高的 64 个候选词计算反向 KL。训练时跳过就绪度探测、答案判定和教师 top-k 筛选。

[Δ-OPD](scripts/train_delta_opd.sh) 在每轮交互的边界，用学生模型对参考答案的逐词平均对数概率表示答题就绪度 $V_t$。当 $|V_{t+1}-V_t| \le 0.05$，或学生以相同参数重复调用同一工具时，该轮被判为低进展。

| 回合 | 监督方式 |
| --- | --- |
| 有进展的交互 | 在学生 top-64 上计算反向 KL |
| 低进展交互 | 在教师 top-64 上计算正向 KL |
| 最终答案经验证正确，且低进展回合开始时的就绪度严格高于作答前 | 权重为零 |
| 最后一轮 | 仅对经验证正确的答案计算反向 KL，其余情况权重为零 |

两种方法都排除提示词和工具返回内容。Δ-OPD 将受监督位置的损失乘以「当前微批次中受监督回合的平均长度 ÷ 该回合长度」。两种方法最终都按学生生成的词元数取平均，分母包含零权重位置。

[回合判定](train/src/delta_opd.py) · [就绪度探测](train/src/turn_value_probe.py) · [损失函数](train/src/delta_loss.py) · [verl 接入](train/src/delta_patch.py)

## 环境

参考环境为 Linux、Python 3.12、CUDA 12.9 和 FFmpeg。单机训练使用 8 张 80 GB H100，评测使用 4 张。启动脚本直接使用仓库中的 [verl](verl/)。

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install flash-attn==2.8.3.post1 causal-conv1d==1.6.2.post1 --no-build-isolation
```

通过环境变量或仓库根目录下可信且不纳入版本控制的 `.eval_env` 设置凭据。请勿将密钥写入 [config.json](eval/config/config.json)。

- 网页搜索和抓取使用 `SERPER_API_KEY`、`FIRECRAWL_API_KEY`。
- Δ-OPD 训练和评测使用 `JUDGE_BASE_URL`、`JUDGE_API_KEY` 和 `JUDGE_MODEL`。示例默认使用 `qwen3.7-plus`。复现论文评测时，将模型名设为服务端对应的 DeepSeek-V3.2 标识。
- 音频转写单独使用 `DASHSCOPE_API_KEY`。

工具可能将查询、音频和答案文本发送给外部服务。请在无法访问敏感文件的隔离环境中执行模型生成的代码。

## 训练

准备本地模型权重、媒体文件和 JSON 样本列表。每条样本包含 `id`、`question`、`answer` 和 `omni_modal_input`。每个媒体条目包含 `type`（image、audio 或 video）和相对于 `DATA_ROOT` 的 `path`。

```bash
export STUDENT=/path/to/Qwen3.5-4B TEACHER=/path/to/Qwen3.8-27B
export ITEMS=/path/to/train_items.json DATA_ROOT=/path/to/media WORK=/path/to/work

bash scripts/train_delta_opd.sh
bash scripts/train_opd.sh
```

两条训练命令可单独运行。默认批大小为 64，每个提示采样一次，学习率为 `1e-6`，最多更新 100 步。两种方法在 `$WORK` 下分别保存检查点。设置 `DRY_RUN=1` 可预览命令。

[首轮数据构建脚本](train/data/build_online_prompts.py) 首次运行时生成 `$WORK/prompts_online.parquet`。也可以将 `RECORDING` 指向已有的 `incremental.jsonl` 来复用首轮请求，同时保留 `ITEMS` 用于查找元数据。切换数据集或从旧格式升级时，请使用新的 `WORK` 或 `PARQUET` 路径。

## 评测

先合并学生模型检查点，再运行所需的评测脚本。评测标准 OPD 时，将 `delta_opd_27b_to_4b` 改为 `opd_27b_to_4b`，并使用独立的 `OUT` 目录。

```bash
CKPT="$WORK/delta_opd_27b_to_4b/checkpoints/global_step_100"
BASE="$STUDENT" bash scripts/merge_ckpt.sh "$CKPT"
export MODEL="${CKPT}_hf"

ITEMS=/path/to/omnigaia/test.json DATA_ROOT=/path/to/omnigaia \
  OUT=outputs/omnigaia bash scripts/eval_omnigaia.sh
ITEMS=/path/to/visualsimpleqa/items.json DATA_ROOT=/path/to/visualsimpleqa \
  OUT=outputs/visualsimpleqa bash scripts/eval_visualsimpleqa.sh
ITEMS=/path/to/videodr/items.json DATA_ROOT=/path/to/videodr \
  OUT=outputs/videodr bash scripts/eval_videodr.sh
```

各脚本会启动本地 vLLM 服务，默认独立运行 4 次。快速检查可设置 `RUNS=1`。对同一模型和数据集，取 4 份 `$OUT/run_*/metrics_em*.json` 中 `overall.llm_equal` 的平均值。若 VisualSimpleQA 样本提供相应的 `Level` 标签，可读取 `by_level.Hard.llm_equal` 查看困难子集结果。

## 测试与反馈

安装 pytest 后，运行 `python3 -m pytest -q train/tests eval/src/test_release_config.py` 进行离线检查。遇到问题可提交 [GitHub Issue](https://github.com/ATH-MaaS/ProgressOPD/issues) 并提及 [@BowieHsu](https://github.com/BowieHsu)。

ProgressOPD 与 [verl](https://github.com/verl-project/verl) 使用 [Apache 2.0](LICENSE) 许可。[OmniGAIA](https://github.com/RUC-NLPIR/OmniGAIA) 评测框架使用 [MIT](eval/LICENSE) 许可。版权信息见 [NOTICE](NOTICE)。
