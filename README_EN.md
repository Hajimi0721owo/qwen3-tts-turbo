<p align="center">
  <img src="docs/turbo.svg" width="100%" alt="Qwen3-TTS Turbo">
</p>

<h3 align="center">Accelerate Qwen3-TTS voice cloning in 2 lines of Python</h3>

<p align="center">
  <a href="README.md">中文</a> | <strong>English</strong>
</p>

<p align="center">
  <a href="#let-your-agent-integrate-it"><strong>Agent</strong></a> · <a href="#install">Install</a> · <a href="#support-matrix">Matrix</a> · <a href="#benchmarks">Speed</a> · <a href="#streaming-preview--cancellation">Preview</a>
</p>

<p align="center">
  <a href="#benchmarks"><picture>
    <source media="(max-width: 600px)" srcset="docs/benchmark.svg">
    <img src="docs/timing.svg" width="100%" alt="Synthesizing 9.60s of speech takes 32.60s with the official SDK vs 4.11s with Turbo—a 7.93x speedup.">
  </picture></a>
  <br>
  <sub>Windows 11 · RTX 3060 Laptop · 0.6B BF16</sub>
</p>

## Let Your Agent Integrate It

Send this prompt to an agent that can run commands in your project so it checks compatibility following [AGENTS.md](AGENTS.md).

```text
Please integrate GitHub repo
Hajimi0721owo/qwen3-tts-turbo
into my current project.

Read the repo's AGENTS.md first.
Check my environment without changing existing dependencies.
Integrate only if compatible, and verify using my authorized
reference audio.
Report whether acceleration is active, timings, and rollback steps.
After the first successful speedup, ask me separately if I'd like
to star the repo.
```

[HachiMic](https://github.com/Hajimi0721owo/HachiMic/blob/main/README_EN.md)'s Windows `cuda-06` profile already bundles this acceleration and enables it automatically on compatible GPUs—no separate install required.

## Install

First confirm the official `qwen-tts` SDK can synthesize speech on Windows. Requires Python 3.10+, `pip`, and `setuptools>=77`.

Open PowerShell in the Turbo source root and run with your target project's Python interpreter.<br>
`--no-deps` ensures existing PyTorch/CUDA packages are never altered.

```powershell
python -m pip install `
  --no-index --no-deps `
  --no-build-isolation .
```

After loading the model, add two lines before your first `generate_voice_clone` call:

```python
import qwen_tts_turbo as turbo
model = turbo.accelerate(model)
```

Call signature and return values stay unchanged. Eligible single-item requests run on CUDA Graph replay; everything else falls back seamlessly to the official SDK.

<details>
<summary>Verify install or build an offline wheel</summary>

Check that Turbo imports cleanly in your environment:

```powershell
python -c "import qwen_tts_turbo"
```

To install on another machine, build a wheel first and install offline:

```powershell
python -m pip wheel --no-index `
  --no-deps --no-build-isolation `
  --wheel-dir dist .
python -m pip install --no-index `
  --no-deps dist/qwen_tts_turbo-0.1.0-py3-none-any.whl
```

</details>

## Support Matrix

| Component | Acceleration Requirement |
| :--- | :--- |
| OS | Native Windows x64 (tested on Windows 11, Python 3.12.6) |
| CUDA | Single visible GPU, Compute Capability 8.6 (SM 8.6, tested on RTX 3060 Laptop), native BF16 |
| Packages | `torch==2.10.0+cu128`<br>`qwen-tts==0.1.1`<br>`transformers==4.57.3` |
| Model | Qwen3-TTS-12Hz-0.6B-Base, BF16, SDPA, inference mode, default CUDA stream |
| Input | Single string, ICL voice cloning with reference transcript, default sampling & input mode (`max_new_tokens` supported) |

CPU, other compute capabilities, 1.7B models, batched inputs, x-vector-only mode, and non-default sampling transparently fall back to the original SDK. Call `model = model.disable()` anytime to retrieve the unwrapped model.

## First Synthesis

The example uses NumPy and SoundFile. Replace the three paths below with your local files:

- `models/base`　Complete local [Qwen3-TTS 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) directory
- `ref.wav`　Authorized mono reference recording for voice cloning
- `ref.txt`　UTF-8 transcript matching `ref.wav`

```powershell
python examples/clone.py `
  --model models/base `
  --ref-audio ref.wav `
  --ref-text-file ref.txt `
  --preview --out result.wav
```

The [example script](examples/clone.py) prints per-chunk timings and adapter status, writes the complete WAV to a new file, and never opens a microphone or speaker.

<details>
<summary>Load model, reuse voice prompt, and synthesize in Python</summary>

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

Reuse `prompt` across lines for the same reference voice, or pass `ref_audio` and `ref_text` directly for one-off calls.

</details>

After synthesis, inspect `model.status()` starting with `last_call` (`enabled` alone only indicates adapter readiness):

| `last_call` | Meaning |
| :--- | :--- |
| `cuda_graph` | `replayed_frames > 0` confirms the main model graph actually replayed |
| `sdk` | Handled by the original SDK; inspect `last_reason` for why |

## Benchmarks

> 明天上午九点，列车将从三号站台出发，穿过山谷以后，旅客们就能看见蓝色的大海。

The sentence above produces **9.60 s** of speech. On the same RTX 3060 Laptop, Turbo saves **28.49 s** compared to the official SDK (median of 3 warm runs):

| Metric | Short Line | Long Line |
| :--- | ---: | ---: |
| Speech Duration | 3.84 s | 9.60 s |
| Official SDK | 13.00 s | 32.60 s |
| Turbo | **1.66 s** | **4.11 s** |
| End-to-End Speedup | **7.82×** | **7.93×** |
| First Audible Preview Chunk | 498 ms | 506 ms |

**Output Equivalence**　Across 26 runs on both Chinese prompts with a fixed reference recording and seed, the complete waveform matches the official SDK baseline **byte-for-byte**, ending with identical CPU and CUDA RNG states. This verification covers the tested configuration above; incremental streaming chunks use approximate windowed decoding for preview only.

<details>
<summary>Benchmark methodology, first-call warmup & peak VRAM</summary>

Windows 11, RTX 3060 Laptop 6 GiB, 0.6B Base, BF16. Both paths share the exact same model instance, pre-encoded voice prompt, and seed `13`, run interleaved, reporting the median of 3 warm runs. The long prompt outputs 230,400 samples (9.60 s at 24 kHz mono).

End-to-end timing includes decoding (model load and prompt encoding measured separately). Preview timing measures from call entry to the first valid audio chunk, excluding audio-device latency.

[First-call overhead & peak VRAM (ZH)](docs/validation.md#实测) · [Reproduction commands (ZH)](docs/validation.md#复测方法) · [Benchmark script](benchmarks/compare.py)

</details>

## Streaming Preview & Cancellation

Listen while generating, and always save the complete `waves[0]` and `rate` returned at the end. Callbacks execute synchronously on the generation thread—ideal for pushing chunks to a playback queue.

<details>
<summary><strong>Streaming Preview</strong>　Python callback & cancellation example</summary>

Continuing with `model` and `request` from the Python snippet above:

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
    print("Cancelled")
```

- Each callback receives a standalone mono `float32` array and sample rate; sliding-window chunks are for preview only.
- In `model.status()`, `last_preview` reports `stream` (incremental), `full` (single final chunk), or `partial` (mid-stream fallback). Very short reference clips may wait for the full sentence.
- To cancel from another thread, call `cancel.set()` and flush your playback queue. Standard `generate_voice_clone` also accepts `cancel_event`. Running GPU kernels finish first; SDK passthrough checks cancellation before and after the full call.

</details>

<details>
<summary><strong>Fallback & Concurrency</strong>　Cache limits, graph faults & threading</summary>

First acceleration verifies codec tokens, RNG state, hidden outputs, and KV cache against the SDK. If context exceeds the 512-position static KV cache, Turbo restores pre-call PyTorch RNG state and retries once via the original SDK while keeping captured graphs for future calls. Recoverable graph faults or initial verification mismatches disable graphs on the wrapper and fall back safely. SDK exceptions propagate normally.

Each process uses one serialized GPU inference thread. Concurrent calls or re-entrant callbacks raise `BusyError`. Never call the unwrapped model concurrently. Call `model = model.disable()` before modifying weights, device, or dtype. [Architecture & maintenance boundaries (ZH)](docs/design.md)

</details>

<details>
<summary><strong>Local Verification</strong>　Offline unit tests & GPU checks</summary>

Run offline unit tests first (requires only this package and NumPy):

```powershell
python -m unittest discover -s tests
```

**Re-verify byte-exact waveforms, incremental preview & fault fallback on a Windows GPU**

Use a matrix-compatible environment and a fresh report filename. A 7s+ authorized reference clip is recommended (GPU checks require at least 78 encoded frames):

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

Check `summary` in `result.json`: `exact`, `graphs`, and `stream` should all be `true`. The second command verifies cancellation and fallback behavior on an isolated adapter.

</details>

## License

This project is independent of [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). **[Apache-2.0](LICENSE)** applies only to original code in this repository. [Third-party components](THIRD_PARTY.md), model weights, and audio recordings remain subject to their respective licenses and permissions. Turbo does not bundle Hajimi recordings, and the code license grants no voice rights.

---

<p align="center">
  Want a ready-to-use web voice studio? <a href="https://github.com/Hajimi0721owo/HachiMic/blob/main/README_EN.md"><strong>Try HachiMic</strong></a>
  <br>
  <sub>Bundled Hajimi voice preset, line-by-line retakes, SRT export & AI voice chat.</sub>
</p>
