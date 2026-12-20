# 给现有 Qwen3-TTS 项目接入 Turbo

如果用户只用 [HachiMic](https://github.com/Hajimi0721owo/HachiMic/blob/main/docs/windows.md#加速与流式试听)，无需再装 Turbo。Windows `cuda-06` 已内置加速。首次合成后在工作室根目录运行 `.\voice.cmd status --json`，分别看 `cuda_graph` 和 `main_graph` 是否为 `active`。

## 先检查，不改环境

1. 优先复用已下载的 Turbo 仓库。尚未下载时，克隆到独立目录，不要覆盖用户已有项目。进入 Turbo 源码根目录后再执行安装和测试命令。
2. 找到目标项目的模型加载位置和 `generate_voice_clone` 调用。全程使用目标项目实际运行的 Python 解释器，包括下文的 `python` 命令。
3. 对照 [支持矩阵](README.md#支持矩阵) 核对原生 Windows x64、单张可见 CUDA GPU、SM 8.6、原生 BF16、0.6B Base 与 SDPA。逐项比对 PyTorch、qwen-tts 和 Transformers 的精确版本。
4. 不擅自升级、降级或替换已有依赖。条件不符时保留原 SDK，说明差异。需要新环境或额外下载时先征得同意。
5. 确认原 SDK 能用已获授权的本地参考音和逐字稿完成单条合成。不要上传录音、文本或权重，也不要把它们提交到仓库。

## 接入与验证

1. 确认 Python 3.10+、pip 和 `setuptools>=77` 可用。尚未安装时执行 `python -m pip install --no-index --no-deps --no-build-isolation .`，再运行 `python -m unittest discover -s tests`。
2. 在用户项目加载模型后、首次合成前加入 [两行接入代码](README.md#安装)。保留原调用参数，单进程串行推理，不同时调用原模型和包装器。
3. 用相同输入、默认采样和固定种子实测用户项目。合成后读取 `s = model.status()`，仅当 `s["last_call"] == "cuda_graph"` 且 `s["replayed_frames"] > 0` 才确认回放生效。
4. 若未回放，报告 `last_call`、`last_reason` 和 `reason`。导入成功、单测通过或 `enabled` 为真都不足以证明加速。
5. 按 [实测方法](docs/validation.md#复测方法) 运行 `benchmarks/compare.py`，带上 `--runs 3 --require-graphs`。核对 `summary.exact` 和 `summary.graphs`，报告同机预热后的两组耗时中位数及实测倍率。
6. 说明改动及回退方法。运行时用 `model = model.disable()` 取回原对象，永久撤回则移除接入的两行。没有实测的项目明确标注，勿套用仓库示例成绩。
