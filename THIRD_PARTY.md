# 代码许可与第三方组件

Qwen3-TTS Turbo 是独立的加速库。本项目有权授权的自有代码采用 [Apache License 2.0](LICENSE)。第三方组件保留原有的版权、署名和许可条款。下表列出调用关系与上游项目，具体条款以所用版本随附的许可和声明为准。

| 上游项目 | 在本项目中的用途 |
| --- | --- |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | 由官方 SDK 提供模型定义、参考音编码、生成接口与完整音频解码 |
| [PyTorch](https://github.com/pytorch/pytorch) 与 [NVIDIA CUDA](https://developer.nvidia.com/cuda-zone) | 张量运算、采样与 CUDA Graph 捕获和回放 |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | 模型输出类型与生成接口 |
| [NumPy](https://github.com/numpy/numpy) | 试听数组、基准校验与离线测试 |
| [SoundFile](https://github.com/bastibe/python-soundfile) | 示例及真机复测中的音频读写 |
| [setuptools](https://github.com/pypa/setuptools) | Python 包构建 |

这些依赖由使用者的环境提供。项目不随源码或 wheel 分发上述组件、模型权重、录音或音色素材。模型请参阅 [Qwen3-TTS-12Hz-0.6B-Base 模型卡](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) 和对应许可。

模型权重、录音、参考文本和音色涉及的权利分别由各自权利人保留。请仅在具有相应授权的范围内使用。基米（哈基米）音色的相关权利独立于代码许可，本项目不提供该音色，也不授予其使用权。
