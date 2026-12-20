"""Keep the fast path narrower than the SDK. No imports of ML libraries at import time."""
import platform
import sys
from importlib import metadata

from ._errors import Unsupported

_PARAMETERS = (
    "text", "language", "ref_audio", "ref_text", "x_vector_only_mode",
    "voice_clone_prompt", "non_streaming_mode",
)
_SAMPLING = {
    "do_sample": True, "top_p": 1.0, "top_k": 50, "temperature": 0.9,
    "subtalker_dosample": True, "subtalker_top_p": 1.0, "subtalker_top_k": 50,
    "subtalker_temperature": 0.9, "repetition_penalty": 1.05,
}
_KNOWN = set(_PARAMETERS) | set(_SAMPLING) | {"max_new_tokens"}


def request_reason(args, kwargs, defaults):
    """Return an SDK-only reason or None. Never coerce caller values."""
    if len(args) > len(_PARAMETERS) or set(kwargs) - _KNOWN:
        return "options"
    values = dict(zip(_PARAMETERS, args))
    if values.keys() & kwargs.keys():
        return "options"
    values.update(kwargs)
    if not isinstance(values.get("text"), str) or not isinstance(values.get("language"), (str, type(None))):
        return "batch_or_input"
    if values.get("non_streaming_mode", False) is not False:
        return "input_mode"
    if values.get("x_vector_only_mode", False) is not False:
        return "x_vector"
    for name, expected in _SAMPLING.items():
        value = values.get(name)
        if value is None:
            value = defaults.get(name, expected)
        if type(value) is not type(expected) or value != expected:
            return "sampling"
    limit = values.get("max_new_tokens")
    if limit is not None and (type(limit) is not int or limit < 2):
        return "token_limit"
    items = values.get("voice_clone_prompt")
    if items is None:
        if (values.get("ref_audio") is None or isinstance(values["ref_audio"], list)
                or not isinstance(values.get("ref_text"), str) or not values["ref_text"]):
            return "reference"
    elif not isinstance(items, list) or len(items) != 1 or not valid_prompt(items[0]):
        return "prompt"
    return None


def valid_prompt(item):
    shape = getattr(getattr(item, "ref_code", None), "shape", ())
    return (getattr(item, "icl_mode", False) is True and len(shape) == 2
            and shape[1] == 16 and getattr(item, "x_vector_only_mode", None) is False
            and isinstance(getattr(item, "ref_text", None), str) and bool(item.ref_text))


def check_model(sdk):
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise Unsupported("platform")
    if (type(sdk).__module__ != "qwen_tts.inference.qwen3_tts_model"
            or type(sdk).__name__ != "Qwen3TTSModel"):
        raise Unsupported("sdk")
    if sdk.device.type != "cuda":
        raise Unsupported("device")
    model = sdk.model
    if (model.tts_model_size, model.tts_model_type, model.tokenizer_type) != (
            "0b6", "base", "qwen3_tts_tokenizer_12hz"):
        raise Unsupported("model")
    if metadata.version("qwen-tts") != "0.1.1" or metadata.version("transformers") != "4.57.3":
        raise Unsupported("sdk_version")
    import torch
    if torch.__version__ != "2.10.0+cu128":
        raise Unsupported("torch_version")
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 6)
            or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise Unsupported("gpu")
    talker = model.talker
    cfg = talker.model.config
    if (len(talker.model.layers), cfg.hidden_size, cfg.num_attention_heads,
            cfg.num_key_value_heads, cfg.head_dim, talker.config.num_code_groups) != (28, 1024, 16, 8, 128, 16):
        raise Unsupported("architecture")
    if (cfg._attn_implementation != "sdpa" or cfg.sliding_window is not None
            or talker.code_predictor.config._attn_implementation != "sdpa"):
        raise Unsupported("attention")
    return torch


def fingerprint(torch, sdk):
    """Detect changed storage, dtype, device, training and user hooks before replay."""
    if any(k in vars(sdk) for k in ("generate_voice_clone", "create_voice_clone_prompt",
                                    "_prompt_items_to_voice_clone_prompt")):
        raise Unsupported("custom_sdk")
    root = sdk.model
    decoder = root.speech_tokenizer.model.decoder
    marks = [id(sdk), id(root), id(decoder), id(sdk.processor), id(sdk.generate_defaults)]
    for parent in (root, decoder):
        for module in parent.modules():
            if (module.training or module._forward_hooks or module._forward_pre_hooks
                    or hasattr(module, "_hf_hook") or "forward" in vars(module)
                    or "generate" in vars(module)):
                raise Unsupported("training_or_hooks")
            marks.append(id(module))
        for parameter in parent.parameters():
            if parameter.device.type != "cuda" or parameter.dtype != torch.bfloat16:
                raise Unsupported("weights")
            marks.append(parameter.data_ptr())
    return tuple(marks)
