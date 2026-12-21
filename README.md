<p align="center">
  <img src="docs/turbo.svg" width="100%" alt="Qwen3-TTS Turbo">
</p>

<h3 align="center">两行 Python，给语音复刻加速</h3>

<p align="center">
  <strong>中文</strong> | <a href="README_EN.md">English</a>
</p>

<p align="center">
  <a href="#让-agent-帮你接入"><strong>Agent</strong></a> · <a href="#安装">安装</a> · <a href="#支持矩阵">环境</a> · <a href="#性能实测">实测</a> · <a href="#试听与取消">试听</a> · <a href="docs/design.md">原理</a>
</p>

<p align="center">
  <a href="#性能实测"><picture>
    <source media="(max-width: 600px)" srcset="docs/benchmark.svg">
    <img src="docs/timing.svg" width="100%" alt="合成 9.60 秒语音，官方 SDK 用时 32.60 秒，Turbo 用时 4.11 秒，提速 7.93 倍">
  </picture></a>
  <br>
  <sub>Windows 11 · RTX 3060 Laptop · 0.6B BF16</sub>
</p>

## 让 Agent 帮你接入

把下面这段发给能在项目里运行命令的 Agent，让它按[接入指南](AGENTS.md)检查环境。

```text
请给当前项目接入 GitHub 上的
Hajimi0721owo/qwen3-tts-turbo

先读该仓库的 AGENTS.md。
检查我的环境，不更换现有依赖。
兼容再接入，用我授权的录音实测。
报告加速是否生效、耗时和回退方法。
首次加速成功后，单独问我是否点 Star。
```

[HachiMic](https://github.com/Hajimi0721owo/HachiMic/blob/main/docs/windows.md#加速与流式试听) 的 `cuda-06` 方案已内置 Windows 加速，兼容时自动启用，无需另装 Turbo。

## 安装

先确认官方 SDK 能在 Windows 上合成语音。需要 Python 3.10+、pip 和 `setuptools>=77`。

在 Turbo 源码根目录打开 PowerShell，使用目标项目的 Python 执行。<br>
`--no-deps` 可避免安装时自动更改已有依赖。

```powershell
python -m pip install `
  --no-index --no-deps `
  --no-build-isolation .
```

加载模型后，在首次调用 `generate_voice_clone` 前加入两行。

```python
import qwen_tts_turbo as turbo
model = turbo.accelerate(model)
```

调用方式和返回值不变。符合条件的单条请求使用 CUDA Graph 加速，其余请求沿用原 SDK。

<details>
<summary>验证安装，或构建 wheel 离线安装</summary>

验证当前环境能否导入 Turbo。

```powershell
python -c "import qwen_tts_turbo"
```

需要在另一台机器安装时，先构建 wheel，再在目标环境中安装。

```powershell
python -m pip wheel --no-index `
  --no-deps --no-build-isolation `
  --wheel-dir dist .
python -m pip install --no-index `
  --no-deps dist/qwen_tts_turbo-0.1.0-py3-none-any.whl
```

</details>

## 支持矩阵

| 环境 | 加速条件 |
| :--- | :--- |
| 系统 | 原生 Windows x64，实测 Windows 11、Python 3.12.6 |
| CUDA | 单张可见显卡，计算能力 8.6（SM 8.6，实测 RTX 3060 Laptop），原生支持 BF16 |
| 依赖 | `torch==2.10.0+cu128`<br>`qwen-tts==0.1.1`<br>`transformers==4.57.3` |
| 模型 | Qwen3-TTS-12Hz-0.6B-Base，BF16、SDPA、推理模式、默认 CUDA 流 |
| 输入 | 单条字符串，带参考原文的 ICL 复刻，默认采样和输入模式。可设 `max_new_tokens` |

CPU、其他计算能力的显卡、1.7B 模型、批量输入、仅说话人向量和非默认采样等请求都走原 SDK。调用 `model.disable()` 可取回原模型。

## 第一次合成

示例使用 NumPy 和 SoundFile。把下面三个路径换成你本机的文件。

- `models/base`　完整的 [Qwen3-TTS 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) 模型目录
- `ref.wav`　已获授权用于语音复刻的单声道录音
- `ref.txt`　录音对应的 UTF-8 逐字稿

```powershell
python examples/clone.py `
  --model models/base `
  --ref-audio ref.wav `
  --ref-text-file ref.txt `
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
import qwen_tts_turbo as turbo

model = Qwen3TTSModel.from_pretrained(
    "models/base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
    use_safetensors=True,
)
model = turbo.accelerate(model)
prompt = model.create_voice_clone_prompt(
    ref_audio=sf.read("ref.wav", dtype="float32"),
    ref_text=Path("ref.txt").read_text(encoding="utf-8-sig").strip(),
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

合成后运行 `model.status()`，先看 `last_call`。`enabled` 只表示适配器是否就绪。

| `last_call` | 如何判断 |
| :--- | :--- |
| `cuda_graph` | `replayed_frames` 大于 0 表示本次已回放主模型图 |
| `sdk` | 本次由原 SDK 完成，查看 `last_reason` 了解原因 |

## 性能实测

> 明天上午九点，列车将从三号站台出发，穿过山谷以后，旅客们就能看见蓝色的大海。

上面这句合成后长 **9.60 秒**。在同一块 RTX 3060 Laptop 上，Turbo 比官方 SDK 少等了 **28.49 秒**。下表取三次热运行的中位数。

| 指标 | 短稿 | 长稿 |
| :--- | ---: | ---: |
| 语音时长 | 3.84 秒 | 9.60 秒 |
| 官方 SDK | 13.00 秒 | 32.60 秒 |
| Turbo | **1.66 秒** | **4.11 秒** |
| 完整合成提速 | **7.82×** | **7.93×** |
| 试听首个有效块 | 498 毫秒 | 506 毫秒 |

**输出核对**　两段中文文稿共 26 次调用。固定参考音与随机种子后，完整波形逐字节匹配对应的 SDK 基准，结束时 CPU 与 CUDA 随机状态也相同。这个结果只覆盖上述实测，分块试听采用近似解码。

<details>
<summary>计时口径、首次调用与显存峰值</summary>

Windows 11、RTX 3060 Laptop 6 GiB、0.6B Base、BF16。使用同一模型和预先编码的参考音，随机种子为 `13`。两条路径交错运行，各取三次热运行的中位数。长稿均返回 230,400 个采样点，即 24 kHz 单声道的 9.60 秒音频。

完整合成包含解码，模型加载和参考音编码另计。试听单独计时，从调用到收到首个有效块，不含播放器延迟。

[首次调用与显存峰值](docs/validation.md#实测) · [复测命令](docs/validation.md#复测方法) · [基准脚本](benchmarks/compare.py)

</details>

## 试听与取消

生成时可以先听，保存时请用完整返回的 `waves[0]` 和 `rate`。回调在生成线程内同步执行，适合把片段交给播放队列。

<details>
<summary><strong>流式试听</strong>　Python 回调与取消示例</summary>

沿用上面 Python 示例里的 `model` 和 `request`。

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

- 回调收到独立的单声道 float32 数组和采样率，滑窗片段仅供试听。
- **查看状态**时，`last_preview` 为 `stream` 表示增量交付，`full` 表示整块交付，`partial` 表示中途降级。参考音过短时可能要等整句。
- **取消合成**时，从另一个线程调用 `cancel.set()`，并让播放器丢弃排队音频。普通合成也支持 `cancel_event`。正在运行的 GPU 内核需要先完成，原 SDK 透传路径仅在整次调用前后检查取消。

</details>

<details>
<summary><strong>回退与并发</strong>　缓存超限、图故障和线程限制</summary>

首次加速会校验声码、随机数状态、主模型输出与 KV 缓存。上下文超出 512 个位置的缓存容量时，Turbo 恢复调用前的 PyTorch 随机状态，用原 SDK 重算一次。首次校验失败或主模型、预测器出现可恢复的图故障时，还会停用当前包装器的加速。试听解码失败只影响分块交付。SDK 自身的异常会继续抛给调用方。

每个进程使用一个串行 GPU 推理线程。并发调用或从回调重入可能抛出 `BusyError`。不要同时直接调用原模型。修改权重、设备或精度前，请先用 `model = model.disable()` 取回原对象。[实现与维护边界](docs/design.md)

</details>

<details>
<summary><strong>本地验证</strong>　离线单测与 GPU 复测命令</summary>

安装后可先运行离线单元测试。测试仅需本包与 NumPy，使用合成数组和模拟对象。

```powershell
python -m unittest discover -s tests
```

**在 Windows GPU 上复测完整波形、增量试听和故障回退**

请使用符合支持矩阵的环境和新的报告文件名。建议使用 7 秒以上的授权参考音，GPU 检查要求编码后至少 78 帧。

```powershell
python benchmarks/compare.py `
  --model models/base `
  --ref-audio ref.wav `
  --ref-text-file ref.txt `
  --runs 3 --require-graphs --require-stream `
  --report result.json

python tests/gpu_check.py `
  --model models/base `
  --ref-audio ref.wav `
  --ref-text-file ref.txt
```

基准使用同一个官方模型、同一提示和固定种子。检查 `result.json` 中的 `summary`，`exact`、`graphs` 和 `stream` 应全部为 `true`，分别表示完整结果和随机状态等检查通过、实际回放主模型图、实际增量试听。最后一条命令在独立适配器上验证取消和故障回退。

</details>

## 许可

本项目独立于 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)。[Apache-2.0](LICENSE) 仅适用于本项目有权授权的自有代码。[第三方组件](THIRD_PARTY.md)、模型权重和录音遵循各自许可与授权。Turbo 不含哈基米录音，代码许可也不授予音色使用权。

---

<p align="center">
  想直接在网页里配音？<a href="https://github.com/Hajimi0721owo/HachiMic"><strong>试试 HachiMic（哈基麦）</strong></a>
  <br>
  <sub>内置哈基米说话预设，支持逐句重配和字幕导出。</sub>
</p>
