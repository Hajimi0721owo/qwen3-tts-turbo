![Qwen3-TTS Turbo](docs/turbo.svg)

[安装](#安装)　·　[兼容性](#支持矩阵)　·　[实测](#性能实测)　·　[试听](#试听与取消)　·　[原理](docs/design.md)

## 4.11 秒，合成 9.60 秒语音

RTX 3060 Laptop 6 GiB 上，0.6B Base 的合成速度是官方 SDK 的 **7.93 倍**。[三次热运行中位数](docs/validation.md)

Turbo 用 CUDA Graph 加速 Windows 上的语音复刻。在官方 SDK 加载模型后加入两行代码。

```python
from qwen_tts_turbo import accelerate
model = accelerate(model)
```

照常调用 `model.generate_voice_clone(...)`。Turbo 加速带参考原文的单条复刻请求，其余请求交给原 SDK。

想直接在网页里配音？试试我们的本地声音工作室 [HachiMic（哈基麦）](https://github.com/Hajimi0721owo/HachiMic)，内置哈基米说话预设，支持逐句重配和字幕导出。

## 安装

在能运行官方 SDK 的环境中，从包含 `pyproject.toml` 的源码根目录执行。需要 Python ≥3.10、pip 和 `setuptools>=77`。以下 PowerShell 命令使用本地构建工具，不下载或替换推理依赖。

```powershell
python -m pip install --no-index `
  --no-deps --no-build-isolation .
python -c "import qwen_tts_turbo"
```

<details>
<summary>先构建 wheel，再安装到另一个推理环境</summary>

```powershell
python -m pip wheel --no-index `
  --no-deps --no-build-isolation `
  --wheel-dir dist .
python -m pip install --no-index `
  --no-deps dist/qwen_tts_turbo-0.1.0-py3-none-any.whl
```

</details>

## 支持矩阵

| 项目 | 加速条件 |
| --- | --- |
| Windows | 原生 x64，实测 Windows 11、Python 3.12.6 |
| CUDA | 单张可见 CUDA 显卡，计算能力 8.6，原生支持 BF16 |
| Python | `torch==2.10.0+cu128`<br>`qwen-tts==0.1.1`<br>`transformers==4.57.3` |
| Base | Qwen3-TTS-12Hz-0.6B-Base，BF16、SDPA、推理模式、默认 CUDA 流 |
| ICL | 单条字符串、带原文的 ICL 复刻、默认采样和输入模式。可设 `max_new_tokens` |

CPU、其他计算能力的显卡、1.7B 模型、批量输入、仅说话人向量和非默认采样等请求沿用原 SDK。

## 第一次合成

准备完整的[本地模型](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)、获准用于语音复刻的单声道 `reference.wav` 和对应的 UTF-8 原文 `reference.txt`。示例还需要 NumPy 和 SoundFile。

```powershell
python examples/clone.py `
  --model models/Qwen3-TTS-12Hz-0.6B-Base `
  --ref-audio reference.wav `
  --ref-text-file reference.txt `
  --preview --out result.wav
```

[示例脚本](examples/clone.py) 打印分块耗时与模型状态，把完整音频写入新文件，不打开麦克风或播放器。

<details>
<summary>在 Python 中加载模型、复用参考音并合成</summary>

```python
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
from qwen_tts_turbo import accelerate

model = Qwen3TTSModel.from_pretrained(
    "models/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
    use_safetensors=True,
)
model = accelerate(model)
prompt = model.create_voice_clone_prompt(
    ref_audio=sf.read("reference.wav", dtype="float32"),
    ref_text=Path("reference.txt").read_text(encoding="utf-8-sig").strip(),
)
request = dict(
    text="列车穿过山谷，远处就是大海。",
    language="Chinese",
    voice_clone_prompt=prompt,
)
waves, rate = model.generate_voice_clone(**request)
print(model.status())
```

同一参考音可重复使用 `prompt`。单次调用也可照常传 `ref_audio` 和 `ref_text`。

</details>

**怎样确认加速生效？** 合成后查看 `model.status()`。当 `last_call` 为 `cuda_graph` 且 `replayed_frames` 大于零时，本次确实回放了主模型图。若为 `sdk`，查看 `last_reason` 可定位原因。`enabled` 只表示适配器已就绪。

## 性能实测

[![长稿完整合成提速 7.93 倍](docs/benchmark.svg)](docs/validation.md)

> 明天上午九点，列车将从三号站台出发，穿过山谷以后，旅客们就能看见蓝色的大海。

这段长稿的合成时间从 **32.60 秒** 缩短到 **4.11 秒**，少等 **28.49 秒**。用同一个模型和预先编码的参考音，固定种子为 `13`，分别调用官方 SDK 和 Turbo。两条路径都返回 **230,400 个采样点**，即 24 kHz 单声道的 **9.60 秒**音频。

| 指标 | 短稿 | 长稿 |
| :--- | ---: | ---: |
| 语音时长 | 3.84 秒 | 9.60 秒 |
| 官方 SDK | 13.00 秒 | 32.60 秒 |
| Turbo | **1.66 秒** | **4.11 秒** |
| 完整合成提速 | **7.82×** | **7.93×** |
| 试听首个有效块 | 498 毫秒 | 506 毫秒 |

Windows 11、RTX 3060 Laptop 6 GiB、0.6B Base、BF16。两条路径交错运行，各取三次热运行的中位数。完整合成包含解码，模型加载和参考音编码另计。试听单独计时，从调用到收到首个有效块，不含播放器延迟。

**加速后，声音变了吗？** 两段中文文稿共调用 26 次。固定参考音和随机种子后，每次返回的完整波形都与对应的官方 SDK 基准逐字节一致，生成结束时的 CPU 和 CUDA 随机状态也相同。此结论仅覆盖上述实测，分块试听采用近似解码。

[首次调用与显存峰值](docs/validation.md#实测) · [复测命令](docs/validation.md#复测方法) · [基准脚本](benchmarks/compare.py)

## 试听与取消

使用上方 Python 示例中的 `model` 和 `request`。回调在生成线程内同步执行，适合把新片段交给播放队列。

```python
from threading import Event
import qwen_tts_turbo as turbo

cancel = Event()

def receive(samples, rate):
    print(len(samples), rate)

try:
    preview = model.preview_voice_clone
    waves, rate = preview(
        **request,
        on_chunk=receive,
        cancel_event=cancel,
    )
except turbo.GenerationCancelled:
    print("已取消")
```

- **保存音频**时使用最终返回的 `waves[0]` 和 `rate`。回调收到独立的单声道 float32 数组和采样率，滑窗片段仅供试听。
- **查看状态**时，`last_preview` 为 `stream` 表示增量交付，`full` 表示整块交付，`partial` 表示中途降级。参考音过短时可能要等整句。
- **取消合成**时，从另一个线程调用 `cancel.set()`，并让播放器丢弃排队音频。普通合成也支持 `cancel_event`。正在运行的 GPU 内核需要先完成，原 SDK 透传路径仅在整次调用前后检查取消。

## 回退与并发

首次加速会校验声码、随机数状态、主模型输出与 KV 缓存。上下文超出 512 个位置的缓存容量时，Turbo 恢复调用前的 PyTorch 随机状态，用原 SDK 重算一次。首次校验失败或主模型、预测器出现可恢复的图故障时，还会停用当前包装器的加速。试听解码失败只影响分块交付。SDK 自身的异常会继续抛给调用方。

每个进程使用一个串行 GPU 推理线程。并发调用或从回调重入可能抛出 `BusyError`。不要同时直接调用原模型。修改权重、设备或精度前，请先用 `model = model.disable()` 取回原对象。[实现与维护边界](docs/design.md)

## 本地验证

安装后可先运行离线单元测试。测试仅需本包与 NumPy，使用合成数组和模拟对象。

```powershell
python -m unittest discover -s tests
```

<details>
<summary>在 Windows GPU 上复测完整波形、增量试听和故障回退</summary>

请使用符合支持矩阵的环境和新的报告文件名。建议使用 7 秒以上的授权参考音，GPU 检查要求编码后至少 78 帧。

```powershell
python benchmarks/compare.py `
  --model models/Qwen3-TTS-12Hz-0.6B-Base `
  --ref-audio reference.wav `
  --ref-text-file reference.txt `
  --runs 3 --require-graphs --require-stream `
  --report result.json

python tests/gpu_check.py `
  --model models/Qwen3-TTS-12Hz-0.6B-Base `
  --ref-audio reference.wav `
  --ref-text-file reference.txt
```

基准使用同一个官方模型、同一提示和固定种子。检查 `result.json` 中的 `summary`，`exact`、`graphs` 和 `stream` 应全部为 `true`，分别表示完整结果和随机状态等检查通过、实际回放主模型图、实际增量试听。最后一条命令在独立适配器上验证取消和故障回退。

</details>

## 许可

本项目独立于 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)。[Apache-2.0](LICENSE) 仅适用于本项目有权授权的自有代码。[第三方组件](THIRD_PARTY.md)、模型权重和录音遵循各自许可与授权。

基米（哈基米）音色的权利独立，本项目不提供该音色，也不随代码授予相关使用权。
