"""Roccoro — Native ROCm/HIP Kokoro-82M TTS engine."""

from .build import build_engine, detect_gpu_arch
from .engine import (
    BUILTIN_KOKORO_VOCAB,
    KOKORO_REPO,
    MAGIC_READY,
    MAGIC_REQ,
    MAGIC_RESP,
    SAMPLE_RATE,
    KokoroEngine,
    MisakiG2P,
    cache_dir,
    decode_response_frame,
    encode_request_frame,
    find_engine_binary,
    find_weights,
    is_available,
    load_kokoro_vocab,
    load_voice_pack,
    normalize_text,
    phonemes_to_token_ids,
    write_wav,
)

__version__ = "0.1.5"

__all__ = [
    "__version__",
    "BUILTIN_KOKORO_VOCAB",
    "KOKORO_REPO",
    "MAGIC_READY",
    "MAGIC_REQ",
    "MAGIC_RESP",
    "SAMPLE_RATE",
    "KokoroEngine",
    "MisakiG2P",
    "build_engine",
    "cache_dir",
    "decode_response_frame",
    "detect_gpu_arch",
    "encode_request_frame",
    "find_engine_binary",
    "find_weights",
    "is_available",
    "load_kokoro_vocab",
    "load_voice_pack",
    "normalize_text",
    "phonemes_to_token_ids",
    "write_wav",
]
