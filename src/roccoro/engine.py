"""Torch-free Misaki G2P + persistent native ROCm/HIP Kokoro-82M engine."""

from __future__ import annotations

import atexit
import ctypes
import importlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
import zipfile

import numpy as np
from tqdm import tqdm

SAMPLE_RATE = 24_000
KOKORO_REPO = "hexgrad/Kokoro-82M"

MAGIC_READY = 0x4B484F4B  # "KHOK"
MAGIC_REQ = 0x4B485251    # "KHRQ"
MAGIC_RESP = 0x4B485250   # "KHRP"

# Exact Kokoro-82M vocab (from hexgrad/Kokoro-82M config.json) as offline fallback
BUILTIN_KOKORO_VOCAB: dict[str, int] = {
    ";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6,
    "\u2014": 9, "\u2026": 10, '"': 11, "(": 12, ")": 13,
    "\u201c": 14, "\u201d": 15, " ": 16, "\u0303": 17,
    "\u02a3": 18, "\u02a5": 19, "\u02a6": 20, "\u02a8": 21,
    "\u1d5d": 22, "\uab67": 23,
    "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "\u1d4a": 42,
    "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48,
    "h": 50, "i": 51, "j": 52, "k": 53, "l": 54, "m": 55,
    "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61,
    "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68,
    "\u0251": 69, "\u0250": 70, "\u0252": 71, "\u00e6": 72, "\u03b2": 75,
    "\u0254": 76, "\u0255": 77, "\u00e7": 78, "\u0256": 80, "\u00f0": 81,
    "\u02a4": 82, "\u0259": 83, "\u025a": 85, "\u025b": 86, "\u025c": 87,
    "\u025f": 90, "\u0261": 92, "\u0265": 99, "\u0268": 101, "\u026a": 102,
    "\u029d": 103, "\u026f": 110, "\u0270": 111, "\u014b": 112, "\u0273": 113,
    "\u0272": 114, "\u0274": 115, "\u00f8": 116, "\u0278": 118, "\u03b8": 119,
    "\u0153": 120, "\u0279": 123, "\u027e": 125, "\u027b": 126, "\u0281": 128,
    "\u027d": 129, "\u0282": 130, "\u0283": 131, "\u0288": 132, "\u02a7": 133,
    "\u028a": 135, "\u028b": 136, "\u028c": 138, "\u0263": 139, "\u0264": 140,
    "\u03c7": 142, "\u028e": 143, "\u0292": 147, "\u0294": 148, "\u02c8": 156,
    "\u02cc": 157, "\u02d0": 158, "\u02b0": 162, "\u02b2": 164, "\u2193": 169,
    "\u2192": 171, "\u2197": 172, "\u2198": 173, "\u1d7b": 177,
}


def cache_dir() -> Path:
    """Return the XDG cache directory for roccoro binaries, weights, and voices."""
    env_dir = os.environ.get("ROCCORO_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "roccoro"


def _package_csrc_dir() -> Path:
    return Path(__file__).resolve().parent / "csrc"


def _legacy_mumblebee_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "mumblebee"


def find_engine_binary() -> Path | None:
    """Locate the compiled `roccoro-engine` (or legacy `kokoro_hip_cli`) binary."""
    for env_key in ("ROCCORO_BIN", "MUMBLEBEE_KOKORO_HIP_BIN"):
        env_bin = os.environ.get(env_key)
        if env_bin:
            p = Path(env_bin).expanduser()
            if p.is_file() and os.access(p, os.X_OK):
                return p
    csrc = _package_csrc_dir()
    cdir = cache_dir()
    legacy = _legacy_mumblebee_cache_dir()
    for cand in (
        csrc / "roccoro-engine",
        csrc / "kokoro_hip_cli",
        cdir / "roccoro-engine",
        cdir / "kokoro_hip_cli",
        legacy / "roccoro-engine",
        legacy / "kokoro_hip_cli",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    for name in ("roccoro-engine", "kokoro_hip_cli"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_weights() -> Path | None:
    """Locate the exported `kokoro_v1_fp32.khip` weight bundle."""
    for env_key in ("ROCCORO_WEIGHTS", "MUMBLEBEE_KOKORO_HIP_WEIGHTS"):
        env_w = os.environ.get(env_key)
        if env_w:
            p = Path(env_w).expanduser()
            if p.is_file():
                return p
    cdir = cache_dir()
    csrc = _package_csrc_dir()
    legacy = _legacy_mumblebee_cache_dir()
    for cand in (
        cdir / "kokoro_v1_fp32.khip",
        legacy / "kokoro_v1_fp32.khip",
        csrc / "kokoro_v1_fp32.khip",
        Path.cwd() / "kokoro_v1_fp32.khip",
    ):
        if cand.is_file():
            return cand
    return None


def is_available() -> bool:
    """Return True when ROCm `/dev/kfd`, the compiled engine binary, and `.khip` weights exist."""
    return (
        Path("/dev/kfd").exists()
        and find_engine_binary() is not None
        and find_weights() is not None
    )


def load_kokoro_vocab() -> dict[str, int]:
    """Return the exact Kokoro-82M phoneme vocabulary map (100% offline)."""
    return dict(BUILTIN_KOKORO_VOCAB)


def download_hf_file(
    repo_id: str,
    filename: str,
    dest: Path | None = None,
    show_progress: bool = False,
) -> Path:
    """Download a file from Hugging Face using stdlib `urllib.request` with local caching.

    Also reuses any existing `~/.cache/huggingface/hub/` snapshot offline if present.
    """
    target = dest if dest is not None else cache_dir() / "hf" / repo_id.replace("/", "--") / filename
    if target.is_file() and target.stat().st_size > 0:
        return target

    # Reuse existing Hugging Face hub snapshot if already downloaded on this machine
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    snap_root = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if snap_root.is_dir():
        for snap in sorted(snap_root.iterdir(), reverse=True):
            cand = snap / filename
            if cand.is_file() and cand.stat().st_size > 0:
                return cand

    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "roccoro/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.part")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            pbar = tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                desc=f"Downloading {Path(filename).name}",
                disable=not show_progress,
            )
            try:
                with tmp_path.open("wb") as out_f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        pbar.update(len(chunk))
            finally:
                pbar.close()
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _read_pt_tensor_no_torch(pt_path: Path) -> np.ndarray:
    """Read a single-tensor PyTorch `.pt` zip archive directly with stdlib `zipfile` + NumPy."""
    with zipfile.ZipFile(pt_path, "r") as zf:
        data_entries = [n for n in zf.namelist() if "/data/" in n]
        if not data_entries:
            raise ValueError(f"No tensor data found in PyTorch archive {pt_path}")
        raw = zf.read(data_entries[0])
    arr = np.frombuffer(raw, dtype="<f4").copy()
    if arr.size % 256 != 0:
        raise ValueError(f"Unexpected voice tensor size {arr.size} in {pt_path}")
    return arr.reshape(-1, 256)


def _load_single_voice_np(voice: str) -> np.ndarray:
    """Load a Kokoro voice pack as float32 [N, 256] without importing torch."""
    vpath = Path(voice).expanduser()
    if vpath.is_file():
        if vpath.suffix == ".bin":
            return np.fromfile(vpath, dtype=np.float32).reshape(-1, 256)
        if vpath.suffix == ".pt":
            return _read_pt_tensor_no_torch(vpath)

    for vdir in (cache_dir() / "voices", _legacy_mumblebee_cache_dir() / "voices"):
        cached_bin = vdir / f"{voice}.bin"
        if cached_bin.is_file():
            return np.fromfile(cached_bin, dtype=np.float32).reshape(-1, 256)

    pt_path = download_hf_file(KOKORO_REPO, f"voices/{voice}.pt")
    arr = _read_pt_tensor_no_torch(pt_path)
    cached_bin = cache_dir() / "voices" / f"{voice}.bin"
    try:
        cached_bin.parent.mkdir(parents=True, exist_ok=True)
        arr.astype(np.float32, copy=False).tofile(cached_bin)
    except OSError:
        pass
    return arr


def load_voice_pack(voice: str) -> np.ndarray:
    """Load a single or comma-blended Kokoro voice pack as float32 [N, 256] without torch."""
    parts = [v.strip() for v in voice.split(",") if v.strip()]
    if not parts:
        raise ValueError("Voice name cannot be empty")
    packs = [_load_single_voice_np(p) for p in parts]
    if len(packs) == 1:
        return packs[0]
    min_rows = min(p.shape[0] for p in packs)
    return np.mean([p[:min_rows] for p in packs], axis=0).astype(np.float32)


def phonemes_to_token_ids(ps: str, vocab: dict[str, int]) -> list[int]:
    """Map a Kokoro phoneme string to padded [0, ..., 0] token IDs."""
    ids = [i for i in (vocab.get(ch) for ch in ps) if i is not None]
    if not ids:
        return []
    if len(ids) > 510:
        ids = ids[:510]
    return [0, *ids, 0]


def _ensure_spacy_en_model(model_name: str = "en_core_web_sm") -> None:
    """Ensure spaCy's English model is importable even inside ephemeral `uvx` venvs without `pip`."""
    import spacy

    if spacy.util.is_package(model_name):
        return

    model_dir = cache_dir() / "spacy_models"
    if (model_dir / model_name).is_dir():
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
            importlib.invalidate_caches()
        if spacy.util.is_package(model_name):
            return

    parts = spacy.__version__.split(".")
    mm = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else "3.8"
    versions = [f"{mm}.0"]
    if mm != "3.8":
        versions.append("3.8.0")

    model_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for ver in versions:
        url = (
            f"https://github.com/explosion/spacy-models/releases/download/"
            f"{model_name}-{ver}/{model_name}-{ver}-py3-none-any.whl"
        )
        try:
            with tempfile.NamedTemporaryFile(suffix=".whl", delete=False) as tf:
                tmp_whl = Path(tf.name)
            try:
                urllib.request.urlretrieve(url, tmp_whl)
                with zipfile.ZipFile(tmp_whl, "r") as zf:
                    zf.extractall(model_dir)
            finally:
                tmp_whl.unlink(missing_ok=True)
            if str(model_dir) not in sys.path:
                sys.path.insert(0, str(model_dir))
            importlib.invalidate_caches()
            if spacy.util.is_package(model_name):
                return
        except Exception as exc:
            last_err = exc
    if last_err is not None:
        raise RuntimeError(f"Failed to fetch spaCy model {model_name}: {last_err}") from last_err


_ESPEAK_LOCK = threading.Lock()
_ESPEAK_LIB: ctypes.CDLL | None = None
_ESPEAK_VOICE: bytes | None = None


def _get_espeak_lib() -> ctypes.CDLL:
    global _ESPEAK_LIB
    if _ESPEAK_LIB is not None:
        return _ESPEAK_LIB
    import espeakng_loader

    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.espeak_Initialize.restype = ctypes.c_int
    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_SetVoiceByName.restype = ctypes.c_int
    lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
    # AUDIO_OUTPUT_SYNCHRONOUS=2, espeakINITIALIZE_DONT_EXIT=0x8000
    sr = lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode("utf-8"), 0x8000)
    if sr < 0:
        raise RuntimeError(f"espeak_Initialize failed (code {sr})")
    _ESPEAK_LIB = lib
    return lib


class _CtypesEspeakFallback:
    """Direct ctypes espeak-ng fallback matching `misaki.espeak.EspeakFallback` without `phonemizer`."""

    E2M = sorted(
        {
            "\u0294\u02ccn\u0329": "\u0294n",
            "\u0294n\u0329": "\u0294n",
            "a^\u026a": "I",
            "a^\u028a": "W",
            "d^\u0292": "\u02a4",
            "e^\u026a": "A",
            "e": "A",
            "t^\u0283": "\u02a7",
            "\u0254^\u026a": "Y",
            "\u0259^l": "\u1d4al",
            "\u02b2o": "jo",
            "\u02b2\u0259": "j\u0259",
            "\u02b2": "",
            "\u025a": "\u0259\u0279",
            "r": "\u0279",
            "x": "k",
            "\u00e7": "k",
            "\u0250": "\u0259",
            "\u026c": "l",
            "\u0303": "",
        }.items(),
        key=lambda kv: -len(kv[0]),
    )
    _PHONEME_MODE = 2 | 0x80 | (ord("^") << 8)  # IPA + '^' tie marker

    def __init__(self, british: bool = False):
        self.british = british
        self._voice = b"en-gb" if british else b"en-us"
        with _ESPEAK_LOCK:
            _get_espeak_lib()

    @classmethod
    def convert_ipa(cls, raw_ipa: str, british: bool = False) -> str:
        ps = raw_ipa.strip()
        for old, new in cls.E2M:
            ps = ps.replace(old, new)
        ps = re.sub(r"(\S)\u0329", "\u1d4a\\1", ps).replace("\u0329", "")
        if british:
            ps = ps.replace("e^\u0259", "\u025b\u02d0").replace("i\u0259", "\u026a\u0259").replace("\u0259^\u028a", "Q")
        else:
            ps = (
                ps.replace("o^\u028a", "O")
                .replace("\u025c\u02d0\u0279", "\u025c\u0279")
                .replace("\u025c\u02d0", "\u025c\u0279")
                .replace("\u026a\u0259", "i\u0259")
                .replace("\u02d0", "")
            )
        ps = ps.replace("o", "\u0254").replace("\u027e", "T").replace("\u0294", "t")
        return ps.replace("^", "")

    def __call__(self, token) -> tuple[str | None, int | None]:
        global _ESPEAK_VOICE
        text = getattr(token, "text", str(token))
        if not text:
            return None, None
        buf = ctypes.create_string_buffer(text.encode("utf-8"))
        ptr = ctypes.c_void_p(ctypes.addressof(buf))
        parts: list[str] = []
        with _ESPEAK_LOCK:
            lib = _get_espeak_lib()
            if _ESPEAK_VOICE != self._voice:
                lib.espeak_SetVoiceByName(self._voice)
                _ESPEAK_VOICE = self._voice
            while ptr.value:
                out = lib.espeak_TextToPhonemes(ctypes.byref(ptr), 1, self._PHONEME_MODE)
                if out:
                    parts.append(out.decode("utf-8", errors="replace"))
        raw = " ".join(parts).strip()
        if not raw:
            return None, None
        return self.convert_ipa(raw, british=self.british), 2


_INTRAWORD_APOS_RE = re.compile(r"(?<=\w)[\u2018\u2019\u2032\u02bc](?=\w)")
_PLURAL_POSS_RE = re.compile(r"(?<=\w[sSzZ])\u2019(?=$|[\s,.;:!?)\]])")


def normalize_text(text: str) -> str:
    """Normalize typographic apostrophes and non-breaking hyphens for Misaki G2P.

    Prevents Misaki from turning curly-apostrophe contractions (`didn’t` -> `"did"`)
    and possessives (`Darwin’s` -> `"Darwin ess"`) into mangled pronunciations,
    while preserving paired `‘single quotes’`.
    """
    text = text.replace("\u2011", "-")
    text = _INTRAWORD_APOS_RE.sub("'", text)
    if "\u2019" in text:
        def _fix_plural(m: re.Match[str]) -> str:
            prefix = text[: m.start()]
            # Preserve closing curly quote if an opening ‘ is currently open
            if prefix.count("\u2018") > prefix.count("\u2019"):
                return m.group(0)
            return "'"

        text = _PLURAL_POSS_RE.sub(_fix_plural, text)
    return text


_MISAKI_GOLD_FIXES_US: dict[str, str] = {
    # Misaki ships Latin/noun plurals overwriting common English verbs (e.g. "im-AY-gin-eez").
    "imagines": "ɪmˈæʤənz",
    "paralyzes": "pˈɛɹəlˌIzəz",
    "dives": "dˈIvz",
}
_MISAKI_GOLD_FIXES_UK: dict[str, str] = {
    "imagines": "ɪmˈaʤɪnz",
    "paralyzes": "pˈaɹəlIzɪz",
    "dives": "dˈIvz",
}


class MisakiG2P:
    """Lightweight Misaki G2P wrapper matching Kokoro KPipeline tokenization without torch."""

    def __init__(self, lang_code: str = "a"):
        lang = lang_code.lower()
        aliases = {"en-us": "a", "en-gb": "b"}
        lang = aliases.get(lang, lang)
        self.lang_code = lang
        if lang in ("a", "b"):
            _ensure_spacy_en_model("en_core_web_sm")
            from misaki import en

            try:
                fallback = _CtypesEspeakFallback(british=(lang == "b"))
            except Exception:
                fallback = None
            self.g2p = en.G2P(trf=False, british=(lang == "b"), fallback=fallback, unk="")
            self._patch_lexicon(self.g2p.lexicon, british=(lang == "b"))
        else:
            raise ValueError(
                f"MisakiG2P currently supports English lang codes ('a', 'b'); got {lang_code!r}"
            )

    @staticmethod
    def _patch_lexicon(lexicon, british: bool = False) -> None:
        fixes = _MISAKI_GOLD_FIXES_UK if british else _MISAKI_GOLD_FIXES_US
        golds = getattr(lexicon, "golds", None)
        silvers = getattr(lexicon, "silvers", None)
        for word, ipa in fixes.items():
            for key in (word, word.capitalize()):
                if isinstance(golds, dict) and key in golds:
                    golds[key] = ipa
                if isinstance(silvers, dict) and key in silvers:
                    silvers[key] = ipa

    @staticmethod
    def _tokens_to_ps(tokens) -> str:
        return "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in tokens).strip()

    @classmethod
    def _waterfall_last(cls, tokens, next_count: int) -> int:
        waterfall = ("!.?\u2026", ":;", ",\u2014")
        bumps = (")", "\u201d")
        for w in waterfall:
            wset = set(w)
            z = next((i for i, t in reversed(list(enumerate(tokens))) if t.phonemes in wset), None)
            if z is None:
                continue
            z += 1
            if z < len(tokens) and tokens[z].phonemes in bumps:
                z += 1
            if next_count - len(cls._tokens_to_ps(tokens[:z])) <= 510:
                return z
        return len(tokens)

    def _en_tokenize(self, tokens) -> list[str]:
        out: list[str] = []
        tks = []
        pcount = 0
        for t in tokens:
            t.phonemes = "" if t.phonemes is None else t.phonemes
            next_ps = t.phonemes + (" " if t.whitespace else "")
            next_pcount = pcount + len(next_ps.rstrip())
            if next_pcount > 510 and tks:
                z = self._waterfall_last(tks, next_pcount)
                ps = self._tokens_to_ps(tks[:z])
                if ps:
                    out.append(ps[:510])
                tks = tks[z:]
                pcount = len(self._tokens_to_ps(tks))
                if not tks:
                    next_ps = next_ps.lstrip()
            tks.append(t)
            pcount += len(next_ps)
        if tks:
            ps = self._tokens_to_ps(tks)
            if ps:
                out.append(ps[:510])
        return out

    def phonemize_batch(self, text: str, split_pattern: str = r"\n+") -> list[str]:
        segments = re.split(split_pattern, text.strip()) if split_pattern else [text]
        phonemes: list[str] = []
        for seg in segments:
            if not seg.strip():
                continue
            _, tokens = self.g2p(normalize_text(seg))
            phonemes.extend(self._en_tokenize(tokens))
        return phonemes


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF from roccoro-engine (wanted {nbytes} bytes, got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def encode_request_frame(
    token_seqs: list[list[int]],
    styles: list[np.ndarray],
    speed: float,
    max_batch: int = 32,
    base_seed: int = 12345,
) -> bytes:
    """Serialize a batch request frame for `roccoro-engine`."""
    parts = [struct.pack("<IIfI", MAGIC_REQ, len(token_seqs), float(speed), int(max_batch))]
    for idx, (ids, style) in enumerate(zip(token_seqs, styles)):
        s_arr = np.asarray(style, dtype="<f4").reshape(256)
        t_arr = np.asarray(ids, dtype="<i4")
        parts.append(struct.pack("<IQ", len(ids), base_seed + idx))
        parts.append(s_arr.tobytes())
        parts.append(t_arr.tobytes())
    return b"".join(parts)


def decode_response_frame(stream) -> list[np.ndarray]:
    """Read a binary response frame from `roccoro-engine`."""
    hdr = _read_exact(stream, 8)
    magic, num_chunks = struct.unpack("<II", hdr)
    if magic != MAGIC_RESP:
        raise RuntimeError(f"Invalid response magic from roccoro-engine: 0x{magic:08x}")
    waves: list[np.ndarray] = []
    for _ in range(num_chunks):
        (n_samples,) = struct.unpack("<I", _read_exact(stream, 4))
        raw = _read_exact(stream, n_samples * 4) if n_samples > 0 else b""
        waves.append(np.frombuffer(raw, dtype="<f4").copy())
    return waves


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write float32 audio in [-1, 1] to a 16-bit mono PCM WAV file using stdlib `wave`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out


class KokoroEngine:
    """Persistent native ROCm/HIP Kokoro-82M TTS engine."""

    def __init__(
        self,
        voice: str = "af_heart",
        lang_code: str = "a",
        binary_path: str | Path | None = None,
        weights_path: str | Path | None = None,
        arena_mb: int = 768,
        max_batch: int = 32,
        wave_size: int = 64,
    ):
        self.backend = "hip-native"
        self.voice_name = voice
        self.max_batch = max_batch
        self.wave_size = max(max_batch, wave_size)

        bin_p = Path(binary_path).expanduser() if binary_path else find_engine_binary()
        if bin_p is None or not bin_p.is_file():
            raise FileNotFoundError(
                "roccoro-engine binary not found. Compile it with `roccoro build` "
                "(or `make install` in the roccoro repo), or set ROCCORO_BIN."
            )
        w_p = Path(weights_path).expanduser() if weights_path else find_weights()
        if w_p is None or not w_p.is_file():
            raise FileNotFoundError(
                "kokoro_v1_fp32.khip weights not found. Export them once with "
                "`roccoro export-weights` or set ROCCORO_WEIGHTS."
            )

        self.binary_path = bin_p
        self.weights_path = w_p
        self.vocab = load_kokoro_vocab()
        self.pack_np = load_voice_pack(voice)
        self.g2p = MisakiG2P(lang_code=lang_code)
        self._seed_counter = 12345

        cmd = [
            str(bin_p),
            "--weights", str(w_p),
            "--arena-mb", str(arena_mb),
            "--max-batch", str(max_batch),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        atexit.register(self.close)
        try:
            ready_bytes = _read_exact(self._proc.stdout, 4)
            (magic,) = struct.unpack("<I", ready_bytes)
            if magic != MAGIC_READY:
                raise RuntimeError(f"Unexpected ready magic 0x{magic:08x}")
        except Exception as exc:
            err = ""
            if self._proc.stderr is not None:
                try:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            self.close()
            raise RuntimeError(
                f"roccoro-engine failed to start: {exc}" + (f"\n{err}" if err else "")
            ) from exc

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        self._proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(struct.pack("<IIfI", MAGIC_REQ, 0, 1.0, 0))
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
        finally:
            for s in (proc.stdout, proc.stderr):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def __enter__(self) -> KokoroEngine:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def set_voice(self, voice: str) -> None:
        """Switch active voice (supports single name, file path, or comma-blended names)."""
        self.voice_name = voice
        self.pack_np = load_voice_pack(voice)

    def phonemize_batch(self, batch_text: str) -> list[str]:
        return self.g2p.phonemize_batch(batch_text)

    def _format_worker_error(self, exc: BaseException) -> str:
        proc = self._proc
        if proc is None:
            return f"roccoro-engine failed: {exc}"
        rc = proc.poll()
        if rc is None:
            try:
                rc = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                rc = None
        err = ""
        if proc.stderr is not None:
            try:
                err = proc.stderr.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
        prefix = f"roccoro-engine exited unexpectedly (code={rc}): {exc}" if rc is not None else f"roccoro-engine failed: {exc}"
        return f"{prefix}\n{err}" if err else prefix

    def synthesize_phonemes(
        self,
        phonemes_list: list[str],
        model_speed: float = 1.0,
        desc: str = "Synthesizing",
        show_progress: bool = True,
    ) -> list[np.ndarray]:
        n = len(phonemes_list)
        if n == 0:
            return []
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError(self._format_worker_error(RuntimeError("roccoro-engine worker is not running")))

        lengths = [len(p) for p in phonemes_list]
        results: list[np.ndarray] = [np.zeros(0, dtype=np.float32) for _ in range(n)]

        valid_indices: list[int] = []
        valid_ids: list[list[int]] = []
        valid_styles: list[np.ndarray] = []
        max_row = self.pack_np.shape[0] - 1
        for i, ps in enumerate(phonemes_list):
            ids = phonemes_to_token_ids(ps, self.vocab)
            if not ids:
                continue
            row = min(max(len(ps) - 1, 0), max_row)
            valid_indices.append(i)
            valid_ids.append(ids)
            valid_styles.append(self.pack_np[row])

        pbar = tqdm(
            total=sum(lengths),
            desc=desc,
            unit="ph",
            unit_scale=True,
            dynamic_ncols=True,
            disable=not show_progress,
        )
        t0 = time.perf_counter()
        done_chunks = 0
        done_samples = 0
        try:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            for start in range(0, len(valid_indices), self.wave_size):
                end = min(start + self.wave_size, len(valid_indices))
                frame = encode_request_frame(
                    valid_ids[start:end],
                    valid_styles[start:end],
                    speed=model_speed,
                    max_batch=self.max_batch,
                    base_seed=self._seed_counter,
                )
                self._seed_counter += end - start
                try:
                    self._proc.stdin.write(frame)
                    self._proc.stdin.flush()
                    waves = decode_response_frame(self._proc.stdout)
                except (EOFError, BrokenPipeError, OSError) as exc:
                    raise RuntimeError(self._format_worker_error(exc)) from exc
                for idx, arr in zip(valid_indices[start:end], waves):
                    results[idx] = arr
                    done_chunks += 1
                    done_samples += len(arr)
                    pbar.update(lengths[idx])
                if show_progress:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    audio_s = done_samples / SAMPLE_RATE
                    pbar.set_postfix_str(
                        f"{done_chunks}/{n} ch, {audio_s/60:.1f}m, {audio_s/elapsed:.1f}x RT",
                        refresh=False,
                    )
        finally:
            pbar.close()

        return results

    def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        pause_s: float = 0.0,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Synthesize plain text into a single 24 kHz float32 waveform."""
        phonemes = self.phonemize_batch(text)
        waves = self.synthesize_phonemes(phonemes, model_speed=speed, show_progress=show_progress)
        non_empty = [w for w in waves if len(w) > 0]
        if not non_empty:
            return np.zeros(0, dtype=np.float32)
        if pause_s > 0.0 and len(non_empty) > 1:
            gap = np.zeros(int(round(pause_s * SAMPLE_RATE)), dtype=np.float32)
            interleaved: list[np.ndarray] = []
            for idx, w in enumerate(non_empty):
                if idx > 0:
                    interleaved.append(gap)
                interleaved.append(w)
            return np.concatenate(interleaved)
        return np.concatenate(non_empty)

    def synthesize_to_file(
        self,
        text: str,
        output_path: str | Path,
        speed: float = 1.0,
        pause_s: float = 0.0,
        show_progress: bool = False,
    ) -> tuple[Path, float]:
        """Synthesize plain text directly to a 24 kHz WAV file and return (path, duration_s)."""
        audio = self.synthesize(text, speed=speed, pause_s=pause_s, show_progress=show_progress)
        out = write_wav(output_path, audio, sample_rate=SAMPLE_RATE)
        return out, len(audio) / SAMPLE_RATE
