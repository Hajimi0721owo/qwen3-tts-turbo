"""Use an authorized, local reference. This example never opens an audio device."""
import argparse
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--ref-text-file", type=Path, required=True)
    parser.add_argument("--text", default="列车穿过山谷，远处就是大海。")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--preview", action="store_true", help="Print chunk timing only")
    parser.add_argument("--out", type=Path, help="A new full-quality WAV file")
    args = parser.parse_args()
    if not args.model.is_dir() or not args.ref_audio.is_file() or not args.ref_text_file.is_file():
        parser.error("Supply local paths to a model, a mono file and a UTF-8 transcript")
    if args.out and args.out.exists():
        parser.error("Choose a new output filename")

    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from qwen_tts_turbo import accelerate

    sdk = Qwen3TTSModel.from_pretrained(
        str(args.model.resolve()), device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True, local_files_only=True,
    )
    model = accelerate(sdk)
    try:
        reference = sf.read(args.ref_audio, dtype="float32")
        if reference[0].ndim != 1:
            parser.error("Choose a mono recording")
        prompt = model.create_voice_clone_prompt(
            ref_audio=reference, ref_text=args.ref_text_file.read_text(encoding="utf-8-sig").strip(),
        )
        request = dict(text=args.text, language=args.language, voice_clone_prompt=prompt)
        start = perf_counter()

        def receive(samples, sample_rate):
            print(f"Chunk at {perf_counter()-start:.3f}s, {len(samples)/sample_rate:.3f}s of audio")

        if args.preview:
            waves, rate = model.preview_voice_clone(on_chunk=receive, **request)
        else:
            waves, rate = model.generate_voice_clone(**request)
        print(f"Returned {len(waves[0])/rate:.3f}s at {rate} Hz in {perf_counter()-start:.3f}s")
        print(model.status())
        if args.out:
            with args.out.open("x+b") as dest:
                sf.write(dest, waves[0], rate, format="WAV", subtype="PCM_16")
    finally:
        model.disable()


if __name__ == "__main__":
    main()
