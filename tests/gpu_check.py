"""Opt-in CUDA recovery check. Requires a local Base model and authorized reference."""
import argparse
import os
import threading
from pathlib import Path
from unittest.mock import patch


def require(condition, label):
    if not condition:
        raise RuntimeError(label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--ref-text-file", type=Path, required=True)
    args = parser.parse_args()
    if not args.model.is_dir() or not args.ref_audio.is_file() or not args.ref_text_file.is_file():
        parser.error("Pass an existing local model directory, mono file and transcript")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from qwen_tts_turbo import accelerate, BusyError, GenerationCancelled

    sdk = Qwen3TTSModel.from_pretrained(
        str(args.model.resolve()), device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True, local_files_only=True,
    )
    model = accelerate(sdk)
    require(model.status()["enabled"], model.status()["reason"])
    ref = sf.read(args.ref_audio, dtype="float32")
    require(ref[0].ndim == 1, "Use a mono file")
    prompt = model.create_voice_clone_prompt(
        ref_audio=ref, ref_text=args.ref_text_file.read_text(encoding="utf-8-sig").strip(),
    )
    require(prompt[0].ref_code.shape[0] >= 78, "Use a longer reference for first-block cancellation")
    request = dict(text="列车穿过山谷，远处就是大海。", language="Chinese",
                   voice_clone_prompt=prompt, max_new_tokens=160)
    original = sdk.model.talker.model.forward

    def signature(fn, **kwargs):
        torch.manual_seed(13)
        (wave,), rate = fn(**request, **kwargs)
        torch.cuda.synchronize()
        return (rate, wave.dtype.str, wave.tobytes(), torch.cuda.get_rng_state().numpy().tobytes(),
                torch.random.get_rng_state().numpy().tobytes())

    standard = signature(sdk.generate_voice_clone)
    require(signature(model.generate_voice_clone) == standard, "Initial waveform or RNG mismatch")
    require(model.status()["last_call"] == "cuda_graph", "No graph replay")
    cancelled = threading.Event()

    def interrupt(samples, rate):
        require(sdk.model.talker.model.forward == original, "The SDK was modified")
        try:
            model.disable()
        except BusyError:
            cancelled.set()
        else:
            raise RuntimeError("Reentrant disable should fail")

    try:
        signature(model.preview_voice_clone, on_chunk=interrupt, cancel_event=cancelled)
    except GenerationCancelled:
        require(model.status()["chunks"] == 1, "Expected one prefix")
    else:
        raise RuntimeError("Cancellation was not observed")
    require(signature(model.generate_voice_clone) == standard, "Recovery changed the result")

    # Inject faults on this adapter's private helpers only.
    runtime = model._runtime
    require(runtime.decoder.window is not None, "No incremental preview to test")
    sizes = []
    with patch.object(runtime.decoder.window, "decode", side_effect=RuntimeError("test")):
        result = signature(model.preview_voice_clone, on_chunk=lambda x, sr: sizes.append(len(x)))
    require(result == standard and len(sizes) == 1, "Decoder fallback failed")
    require(model.status()["preview"] == "fallback", "Preview remained enabled")
    with patch.object(runtime.talker, "_step", side_effect=RuntimeError("test")):
        require(signature(model.generate_voice_clone) == standard, "SDK retry changed waveform or RNG")
    require(model.status()["last_call"] == "sdk" and not model.status()["enabled"], "No SDK retry")
    require(model.disable() is sdk and sdk.model.talker.model.forward == original, "SDK identity changed")
    print("Passed graph parity, cancellation, reentry, decoder fallback, SDK retry and detach.")


if __name__ == "__main__":
    main()
