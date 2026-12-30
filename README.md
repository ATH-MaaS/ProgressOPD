# ProgressOPD

[简体中文](README.zh-CN.md)

**Δ-OPD** adapts on-policy distillation to the progress of a multimodal agent. The student generates every trajectory and the teacher scores tokens at the states the student visits. The **standard OPD** baseline uses the same data, tools and rollout budget. Only the student is needed at inference.

![ProgressOPD rollout progress comparison](progressopd.gif)

## Methods

[Standard OPD](scripts/train_opd.sh) applies reverse KL on the student's top 64 candidates at every student-generated token. It skips the readiness probe, answer judge and teacher top-k selection during training.

[Δ-OPD](scripts/train_delta_opd.sh) measures readiness $V_t$ as the student's mean token log probability of the reference answer at a turn boundary. A tool interaction stalls when $|V_{t+1}-V_t| \le 0.05$ or repeats an earlier call with the same arguments.

| Turn | Supervision |
| --- | --- |
| Interaction with progress | Reverse KL on the student's top 64 |
| Stall | Forward KL on the teacher's top 64 |
| Stall with readiness strictly above the pre-answer score in a verified successful trajectory | Zero weight |
| Last turn | Reverse KL only for a verified correct answer. All other endings get zero weight. |

Both methods exclude prompts and tool observations. Δ-OPD multiplies each supervised token loss by the mean supervised turn length in the microbatch divided by its own turn length. Both use the mean over student tokens, including zero-weight positions in the denominator.

[Turn rules](train/src/delta_opd.py) · [Readiness](train/src/turn_value_probe.py) · [Losses](train/src/delta_loss.py) · [verl integration](train/src/delta_patch.py)

## Setup

The reference setup uses Linux, Python 3.12, CUDA 12.9, FFmpeg and one node with eight 80 GB H100 GPUs for training and four for evaluation. The scripts use the bundled [verl](verl/) checkout.

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install flash-attn==2.8.3.post1 causal-conv1d==1.6.2.post1 --no-build-isolation
```

Set credentials in the environment or a trusted, untracked `.eval_env` at the repository root. Keep secrets out of [config.json](eval/config/config.json).

- Web tools use `SERPER_API_KEY` and `FIRECRAWL_API_KEY`.
- Δ-OPD training and evaluation use `JUDGE_BASE_URL`, `JUDGE_API_KEY` and `JUDGE_MODEL`. The example defaults to `qwen3.7-plus`. For the paper's evaluation, set the model to your endpoint's DeepSeek-V3.2 identifier.
- Audio transcription uses a separate `DASHSCOPE_API_KEY`.

The tools may send queries, audio and answer text to external services. Run model-generated code on an isolated worker without access to sensitive files.

## Training

Supply local weights, media and a JSON list of items with `id`, `question`, `answer` and `omni_modal_input`. Each media entry contains a `type` (image, audio or video) and a `path` relative to `DATA_ROOT`.

```bash
export STUDENT=/path/to/Qwen3.5-4B TEACHER=/path/to/Qwen3.8-27B
export ITEMS=/path/to/train_items.json DATA_ROOT=/path/to/media WORK=/path/to/work

bash scripts/train_delta_opd.sh
bash scripts/train_opd.sh
```

Run either command independently. Both use a batch of 64, one rollout per prompt, a learning rate of `1e-6` and up to 100 updates. Checkpoints go to separate directories under `$WORK`. Use `DRY_RUN=1` to inspect a command without launching workers.

The [prompt builder](train/data/build_online_prompts.py) creates `$WORK/prompts_online.parquet` once. Set `RECORDING` to reuse the first requests in an `incremental.jsonl` file and keep `ITEMS` set for metadata. Use a fresh `WORK` or `PARQUET` path when changing datasets or upgrading from the old prompt format.

## Evaluation

Merge an actor checkpoint and choose a benchmark. For the baseline, replace `delta_opd_27b_to_4b` with `opd_27b_to_4b` and use a separate `OUT`.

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

Each launcher starts a local vLLM server and runs four evaluations by default. For a quick check set `RUNS=1`. Average `overall.llm_equal` across the four `$OUT/run_*/metrics_em*.json` files for that model and benchmark. The VisualSimpleQA hard subset uses `by_level.Hard.llm_equal` when the items carry the corresponding `Level` labels.

## Tests and contact

With pytest installed, run `python3 -m pytest -q train/tests eval/src/test_release_config.py` for offline checks. For questions, open a [GitHub issue](https://github.com/ATH-MaaS/ProgressOPD/issues) and tag [@BowieHsu](https://github.com/BowieHsu).

ProgressOPD and [verl](https://github.com/verl-project/verl) use [Apache 2.0](LICENSE). The [OmniGAIA](https://github.com/RUC-NLPIR/OmniGAIA) harness uses [MIT](eval/LICENSE). See [NOTICE](NOTICE) for attribution.
