"""Offline, synchronized comparison of a local SDK model and the installed adapter."""
import argparse
import json
import os
import statistics
import time
from importlib import metadata
from pathlib import Path

clock = time.perf_counter


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local 0.6B Base directory")
    parser.add_argument("--ref-audio", type=Path, required=True, help="Authorized mono file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ref-text")
    source.add_argument("--ref-text-file", type=Path, help="UTF-8 transcript")
    parser.add_argument("--text", default="列车穿过山谷，远处就是大海。")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--runs", type=int, default=3, help="Warm runs per path")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--require-graphs", action="store_true")
    parser.add_argument("--require-stream", action="store_true")
    parser.add_argument("--report", type=Path, help="New JSON file without text, audio or paths")
    args = parser.parse_args()
    if not args.model.is_dir() or not args.ref_audio.is_file():
        parser.error("Pass an existing local model directory and reference file")
    if args.ref_text is not None and not args.ref_text.strip():
        parser.error("Provide the authorized reference transcript")
    if args.runs < 1 or args.max_new_tokens < 2:
        parser.error("Use positive runs and at least two tokens")
    if args.report and args.report.exists():
        parser.error("Refusing to overwrite an existing report")
    return args


def playback(chunks, rate):
    """First active block and the minimum playback buffer for this recorded trace."""
    import numpy as np
    joined = np.concatenate([samples for _, samples in chunks])
    width = rate // 100
    frames = joined[:len(joined) // width * width].reshape(-1, width)
    active = np.flatnonzero(np.mean(frames ** 2, axis=1) > 0.008 ** 2)
    onset = int(active[0]) * width if len(active) else len(joined)
    previous = 0
    arrivals = []
    for arrival, samples in chunks:
        if previous + len(samples) > onset:
            arrivals.append((arrival, max(0, previous - onset) / rate))
        previous += len(samples)
    return dict(chunks=len(chunks), first_chunk_s=chunks[0][0],
                first_active_s=arrivals[0][0] if arrivals else None,
                prebuffer_s=max((a - b for a, b in arrivals), default=None),
                preview_samples=len(joined))


def main(args):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    start = clock()
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from qwen_tts_turbo import accelerate
    imports = clock() - start

    start = clock()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("This benchmark requires native CUDA BF16")
    torch.cuda.synchronize()
    device_init = clock() - start
    start = clock()
    sdk = Qwen3TTSModel.from_pretrained(
        str(args.model.resolve()), device_map="cuda:0", dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True, local_files_only=True,
    )
    torch.cuda.synchronize()
    load = clock() - start
    transcript = args.ref_text or args.ref_text_file.read_text(encoding="utf-8-sig").strip()
    sound, rate = sf.read(args.ref_audio, dtype="float32")
    if sound.ndim != 1 or not np.isfinite(sound).all():
        raise SystemExit("Use a finite mono reference")
    start = clock()
    prompt = sdk.create_voice_clone_prompt(ref_audio=(sound, rate), ref_text=transcript)
    torch.cuda.synchronize()
    prompt_time = clock() - start
    kwargs = dict(text=args.text, language=args.language, voice_clone_prompt=prompt,
                  max_new_tokens=args.max_new_tokens)
    rows = []
    reference = None

    def run(path, phase):
        nonlocal reference
        chunks = []

        def receive(samples, sample_rate):
            arrival = clock() - t0
            if sample_rate != 24000 or samples.ndim != 1 or not np.isfinite(samples).all():
                raise RuntimeError("Invalid preview PCM")
            chunks.append((arrival, samples))

        torch.manual_seed(args.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = clock()
        if path == "preview":
            waves, rate = turbo.preview_voice_clone(on_chunk=receive, **kwargs)
        else:
            model = sdk if path == "sdk" else turbo
            waves, rate = model.generate_voice_clone(**kwargs)
        torch.cuda.synchronize()
        elapsed = clock() - t0
        if (len(waves) != 1 or rate != 24000 or waves[0].ndim != 1 or not waves[0].size
                or not np.isfinite(waves[0]).all()):
            raise RuntimeError("Invalid full waveform")
        wave = waves[0]
        audio_s = len(wave) / rate
        signature = (rate, wave.dtype.str, wave.tobytes())
        rng = (torch.cuda.get_rng_state().numpy().tobytes(), torch.random.get_rng_state().numpy().tobytes())
        if reference is None:
            reference = (signature, rng)
        row = dict(path=path, phase=phase, seconds=elapsed, audio_s=audio_s, samples=len(wave),
                   rtf=elapsed / audio_s, exact=reference[0] == signature, same_rng=reference[1] == rng,
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                   peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
        if path != "sdk":
            row.update(turbo.status())
        if path == "preview":
            row.update(playback(chunks, rate))
            row["same_length"] = row["preview_samples"] == len(wave)
        rows.append(row)
        print(json.dumps(row), flush=True)

    # The first SDK call and first graph capture share a process and a cached prompt.
    run("sdk", "first")
    start = clock()
    turbo = accelerate(sdk)
    attach = clock() - start
    run("turbo", "first")
    for i in range(args.runs):
        for path in (("sdk", "turbo") if i % 2 == 0 else ("turbo", "sdk")):
            run(path, "warm")
    run("preview", "first")
    for _ in range(args.runs):
        run("preview", "warm")
    if turbo.disable() is not sdk:
        raise RuntimeError("SDK identity changed")
    run("sdk", "restored")

    def median(path, key):
        values = [r[key] for r in rows if r["path"] == path and r["phase"] == "warm" and r[key] is not None]
        return statistics.median(values) if values else None

    medians = {path: median(path, "seconds") for path in ("sdk", "turbo", "preview")}
    exact = all(r["exact"] and r["same_rng"] and r.get("same_length", True) for r in rows)
    graphed = all(r["last_call"] == "cuda_graph" for r in rows if r["path"] != "sdk")
    streamed = all(r["last_preview"] == "stream" and r["chunks"] > 1 for r in rows if r["path"] == "preview")
    summary = dict(warm_seconds=medians, speedup=medians["sdk"] / medians["turbo"] if exact and graphed else None,
                   first_chunk_s=median("preview", "first_chunk_s"), first_active_s=median("preview", "first_active_s"),
                   prebuffer_s=median("preview", "prebuffer_s"), exact=exact, graphs=graphed, stream=streamed)
    print(json.dumps(summary, indent=2))
    if args.report:
        report = dict(summary=summary, trials=rows, imports_s=imports, device_init_s=device_init,
                      load_s=load, prompt_s=prompt_time,
                      attach_s=attach, gpu=torch.cuda.get_device_name(0), seed=args.seed,
                      versions={n: metadata.version(n) for n in ("torch", "transformers", "qwen-tts", "qwen-tts-turbo")},
                      text_chars=len(args.text), max_new_tokens=args.max_new_tokens,
                      reference_frames=prompt[0].ref_code.shape[0])
        with args.report.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2)
    if not exact or (args.require_graphs and not graphed) or (args.require_stream and not streamed):
        raise SystemExit("Parity or requested execution path failed")


if __name__ == "__main__":
    main(options())
