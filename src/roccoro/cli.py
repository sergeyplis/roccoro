"""Command-line interface for Roccoro (native ROCm/HIP Kokoro-82M TTS)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from . import __version__
from .build import build_engine, detect_gpu_arch
from .engine import (
    KokoroEngine,
    cache_dir,
    find_engine_binary,
    find_weights,
    is_available,
)
from .export import export_weights


def _cmd_info() -> int:
    print(f"roccoro {__version__}")
    print(f"  /dev/kfd     : {'present' if Path('/dev/kfd').exists() else 'missing'}")
    print(f"  GPU arch     : {detect_gpu_arch()}")
    print(f"  cache dir    : {cache_dir()}")
    print(f"  engine binary: {find_engine_binary() or 'NOT FOUND (run `roccoro build`)'}")
    print(f"  weights      : {find_weights() or 'NOT FOUND (run `roccoro export-weights`)'}")
    print(f"  ready        : {is_available()}")
    return 0


def _cmd_build(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="roccoro build", description="Compile the native ROCm/HIP engine binary.")
    ap.add_argument("--arch", default=None, help="Target AMD GPU ISA (default: auto-detect via rocminfo, else gfx1151)")
    ap.add_argument("--rocm-path", default=None, help="ROCm installation root (default: $ROCM_PATH or /opt/rocm)")
    ap.add_argument("--install-dir", default=None, help="Where to install roccoro-engine (default: ~/.cache/roccoro)")
    ap.add_argument("--all", action="store_true", help="Also build verify_fixture and kokoro_bench_hip")
    args = ap.parse_args(argv)
    targets = ("roccoro-engine", "verify_fixture", "kokoro_bench_hip") if args.all else ("roccoro-engine",)
    out = build_engine(arch=args.arch, rocm_path=args.rocm_path, install_dir=args.install_dir, targets=targets)
    print(f"Built and installed: {out}")
    return 0


def _cmd_export(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="roccoro export-weights",
        description="One-time export of Kokoro-82M FP32 folded weights into `.khip` format.",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output .khip path (default: ~/.cache/roccoro/kokoro_v1_fp32.khip)")
    ap.add_argument("--repo-id", default="hexgrad/Kokoro-82M", help="Hugging Face repo ID")
    ap.add_argument("--voices-dir", type=Path, default=None, help="Optional directory to also export raw .bin voice packs")
    ap.add_argument("--voices", nargs="*", default=["af_heart"], help="Voices to export with --voices-dir")
    ap.add_argument("--dump-fixture", type=Path, default=None, help="Optional verification fixture .khip output path")
    args = ap.parse_args(argv)
    export_weights(
        out_path=args.out,
        repo_id=args.repo_id,
        voices_dir=args.voices_dir,
        voices=args.voices,
        dump_fixture=args.dump_fixture,
    )
    return 0


def _cmd_synth(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="roccoro",
        description="Native ROCm/HIP Kokoro-82M TTS (~245x RT on AMD Strix Halo / RDNA3+).",
    )
    ap.add_argument("text", nargs="?", help="Text to synthesize (or pass --text-file / pipe stdin)")
    ap.add_argument("-f", "--text-file", type=Path, help="Read input text from a UTF-8 file")
    ap.add_argument("-o", "--output", type=Path, default=Path("out.wav"), help="Output 24 kHz WAV path (default: out.wav)")
    ap.add_argument("-v", "--voice", default="af_heart", help="Voice name, file path, or comma-blended voices (default: af_heart)")
    ap.add_argument("--lang", default="a", help="Language code: 'a' (US English) or 'b' (UK English)")
    ap.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier (default: 1.0)")
    ap.add_argument("--pause", type=float, default=0.0, help="Optional silence gap in seconds between chunks")
    ap.add_argument("--arena-mb", type=int, default=448, help="GPU scratch arena size in MiB (default: 448)")
    ap.add_argument("--max-batch", type=int, default=32, help="Max dynamic batch size (default: 32)")
    ap.add_argument("--binary", type=Path, default=None, help="Path to roccoro-engine binary")
    ap.add_argument("--weights", type=Path, default=None, help="Path to kokoro_v1_fp32.khip weights")
    ap.add_argument("-q", "--quiet", action="store_true", help="Disable progress bar")
    args = ap.parse_args(argv)

    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        ap.error("Provide text as an argument, --text-file, or stdin (or run `roccoro --help`).")
        return 2

    bin_path = args.binary or find_engine_binary()
    if bin_path is None:
        print("First run: compiling native HIP `roccoro-engine`...", flush=True)
        bin_path = build_engine()

    weights_path = args.weights or find_weights()
    if weights_path is None:
        print("First run: downloading & exporting Kokoro-82M weights (pure NumPy, ~199 MiB)...", flush=True)
        weights_path = export_weights()

    t0 = time.perf_counter()
    with KokoroEngine(
        voice=args.voice,
        lang_code=args.lang,
        binary_path=bin_path,
        weights_path=weights_path,
        arena_mb=args.arena_mb,
        max_batch=args.max_batch,
    ) as engine:
        t_synth = time.perf_counter()
        out_path, audio_s = engine.synthesize_to_file(
            text,
            args.output,
            speed=args.speed,
            pause_s=args.pause,
            show_progress=not args.quiet,
        )
        synth_s = max(time.perf_counter() - t_synth, 1e-6)
    total_s = max(time.perf_counter() - t0, 1e-6)
    print(
        f"Saved {out_path} ({audio_s:.2f}s audio in {synth_s:.2f}s synth / {total_s:.2f}s total, "
        f"{audio_s / synth_s:.1f}x RT)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(
            "usage: roccoro <text | subcommand> [options]\n\n"
            "Native ROCm/HIP Kokoro-82M TTS engine (~245x RT on AMD Strix Halo / RDNA3+).\n\n"
            "subcommands:\n"
            "  build             Compile and install the native HIP `roccoro-engine` binary\n"
            "  export-weights    One-time export of Kokoro-82M weights into `.khip` format\n"
            "  info              Show ROCm device, binary, weights, and cache status\n\n"
            "synthesis:\n"
            "  roccoro \"Hello from Strix Halo!\" -o hello.wav [--voice af_heart]\n"
            "  roccoro --text-file chapter.txt -o chapter.wav\n\n"
            "options:\n"
            "  -h, --help        Show this help message and exit\n"
            "  -V, --version     Show program version and exit"
        )
        return 0
    if args[0] in ("-V", "--version"):
        print(f"roccoro {__version__}")
        return 0

    cmd = args[0]
    if cmd == "info":
        return _cmd_info()
    if cmd == "build":
        return _cmd_build(args[1:])
    if cmd == "export-weights":
        return _cmd_export(args[1:])
    return _cmd_synth(args)


if __name__ == "__main__":
    sys.exit(main())
