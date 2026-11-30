"""Torch-free Kokoro-82M weight exporter into 64-byte-aligned `.khip` format.

Downloads `kokoro-v1_0.pth` from Hugging Face and folds all `weight_norm` pairs
directly in NumPy (zero PyTorch required). Optional `--dump-fixture` still uses
PyTorch + `kokoro` to generate layer-by-layer reference verification fixtures.
"""

from __future__ import annotations

from collections import OrderedDict
import io
import pickle
import struct
from pathlib import Path
from typing import Dict
import zipfile

import numpy as np

from .engine import KOKORO_REPO, cache_dir, download_hf_file, load_voice_pack

KHIP_MAGIC = b"KHIP"
KHIP_VERSION = 1
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_INT32 = 2

_TORCH_DTYPE_MAP = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def write_khip(path: Path, tensors: Dict[str, np.ndarray]) -> None:
    """Write a dictionary of contiguous numpy arrays into a 64B-aligned .khip file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors.keys())
    header_size = 16
    entry_size = 128 + 4 + 4 + 16 + 8 + 8  # 168 bytes
    table_end = header_size + len(names) * entry_size
    cur_offset = (table_end + 63) & ~63

    entries = []
    blobs = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float32:
            dtype = DTYPE_FP32
        elif arr.dtype == np.float16:
            dtype = DTYPE_FP16
        elif arr.dtype == np.int32:
            dtype = DTYPE_INT32
        else:
            raise TypeError(f"Unsupported dtype {arr.dtype} for {name}")
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"Unsupported ndim {arr.ndim} for {name}")
        shape = list(arr.shape) + [1] * (4 - arr.ndim)
        raw = arr.tobytes()
        nbytes = len(raw)
        entries.append((name, dtype, arr.ndim, shape, cur_offset, nbytes))
        blobs.append((cur_offset, raw))
        cur_offset = (cur_offset + nbytes + 63) & ~63

    with path.open("wb") as f:
        f.write(struct.pack("<4sIII", KHIP_MAGIC, KHIP_VERSION, len(names), 0))
        for name, dtype, ndim, shape, offset, nbytes in entries:
            name_b = name.encode("utf-8")
            if len(name_b) >= 128:
                raise ValueError(f"Tensor name too long: {name}")
            name_b = name_b + b"\x00" * (128 - len(name_b))
            f.write(
                struct.pack(
                    "<128sII4IQQ",
                    name_b,
                    dtype,
                    ndim,
                    shape[0],
                    shape[1],
                    shape[2],
                    shape[3],
                    offset,
                    nbytes,
                )
            )
        for offset, raw in blobs:
            pos = f.tell()
            if offset > pos:
                f.write(b"\x00" * (offset - pos))
            f.write(raw)


class _RawStorage:
    __slots__ = ("arr",)

    def __init__(self, arr: np.ndarray):
        self.arr = arr


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
    arr = storage.arr
    if not size:
        return arr[storage_offset].reshape(()).copy()
    return np.lib.stride_tricks.as_strided(
        arr[storage_offset:],
        shape=tuple(size),
        strides=tuple(s * arr.itemsize for s in stride),
    ).copy()


def load_kokoro_pth_numpy(pth_path: Path) -> Dict[str, np.ndarray]:
    """Read `kokoro-v1_0.pth` directly using stdlib `zipfile` + `pickle` + NumPy (zero torch)."""
    with zipfile.ZipFile(pth_path, "r") as zf:
        pkl_entries = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_entries:
            raise ValueError(f"Missing data.pkl in PyTorch checkpoint {pth_path}")
        pkl_name = pkl_entries[0]
        prefix = pkl_name.rsplit("data.pkl", 1)[0]

        class _NumpyTorchUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                if module == "torch" and name in _TORCH_DTYPE_MAP:
                    return _TORCH_DTYPE_MAP[name]
                raise RuntimeError(f"Unsupported checkpoint object: {module}.{name}")

            def persistent_load(self, saved_id):
                _, dtype, key, _, count = saved_id
                raw = zf.read(f"{prefix}data/{key}")
                return _RawStorage(np.frombuffer(raw, dtype=dtype, count=count))

        state = _NumpyTorchUnpickler(io.BytesIO(zf.read(pkl_name))).load()

    flat: Dict[str, np.ndarray] = {}
    for top, sub in state.items():
        if isinstance(sub, dict):
            for sk, arr in sub.items():
                clean_sk = sk[7:] if sk.startswith("module.") else sk
                flat[f"{top}.{clean_sk}"] = np.asarray(arr, dtype=np.float32)
        else:
            clean_top = top[7:] if top.startswith("module.") else top
            flat[clean_top] = np.asarray(sub, dtype=np.float32)
    return flat


def collect_folded_weights_numpy(flat_state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Fold all `weight_g`/`weight_v` pairs in FP32 NumPy and drop unused pooler/trivial norm params."""
    out: Dict[str, np.ndarray] = {}
    for name, arr in flat_state.items():
        if name.endswith(".weight_g"):
            base = name[:-9]
            v = flat_state[base + ".weight_v"].astype(np.float32, copy=False)
            g = arr.astype(np.float32, copy=False)
            norm_axes = tuple(i for i in range(v.ndim) if g.shape[i] == 1)
            norm = np.sqrt(np.sum(v * v, axis=norm_axes, keepdims=True))
            out[base + ".weight"] = (v * (g / np.maximum(norm, 1e-12))).astype(np.float32)
        elif name.endswith(".weight_v") or name.startswith("bert.pooler."):
            continue
        elif (
            ".norm.weight" in name
            or ".norm.bias" in name
            or ".norm1.norm." in name
            or ".norm2.norm." in name
            or ((".adain1." in name or ".adain2." in name) and ".norm." in name)
        ):
            if name.endswith(".weight"):
                assert float(np.max(np.abs(arr - 1.0))) == 0.0, f"Non-trivial {name}"
            else:
                assert float(np.max(np.abs(arr))) == 0.0, f"Non-trivial {name}"
            continue
        else:
            out[name] = arr.astype(np.float32, copy=False)
    return out


def dump_verification_fixture(
    model,
    voice_pack,
    phonemes: str,
    out_path: Path,
    seed: int = 12345,
) -> None:
    """Run KModel step-by-step in FP32 with fixed SineGen noise and dump all layer intermediates."""
    import torch

    with torch.no_grad():
        model.eval()
        vocab = model.vocab
        ids = [vocab[c] for c in phonemes if c in vocab]
        input_ids = torch.tensor([[0, *ids, 0]], dtype=torch.long)
        L = input_ids.shape[1]
        ref_s = voice_pack[len(phonemes) - 1].float().reshape(1, 256)
        s_pred = ref_s[:, 128:]
        s_dec = ref_s[:, :128]

        input_lengths = torch.tensor([L], dtype=torch.long)
        text_mask = torch.zeros((1, L), dtype=torch.bool)

        bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        d = model.predictor.text_encoder(d_en, s_pred, input_lengths, text_mask)
        x_dur, _ = model.predictor.lstm(d)
        dur_logits = model.predictor.duration_proj(x_dur)
        dur_sum = torch.sigmoid(dur_logits).sum(dim=-1)
        pred_dur = torch.round(dur_sum).clamp(min=1).long().squeeze(0)

        indices = torch.repeat_interleave(torch.arange(L), pred_dur)
        T_frames = int(indices.shape[0])
        pred_aln_trg = torch.zeros((L, T_frames), dtype=torch.float32)
        pred_aln_trg[indices, torch.arange(T_frames)] = 1.0
        pred_aln_trg = pred_aln_trg.unsqueeze(0)

        en = d.transpose(-1, -2) @ pred_aln_trg
        shared_out, _ = model.predictor.shared(en.transpose(-1, -2))
        F0 = shared_out.transpose(-1, -2)
        for blk in model.predictor.F0:
            F0 = blk(F0, s_pred)
        F0_pred = model.predictor.F0_proj(F0).squeeze(1)

        N = shared_out.transpose(-1, -2)
        for blk in model.predictor.N:
            N = blk(N, s_pred)
        N_pred = model.predictor.N_proj(N).squeeze(1)

        t_en = model.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg

        dec = model.decoder
        F0_c = dec.F0_conv(F0_pred.unsqueeze(1))
        N_c = dec.N_conv(N_pred.unsqueeze(1))
        x = torch.cat([asr, F0_c, N_c], dim=1)
        dec_encode = dec.encode(x, s_dec)
        asr_res = dec.asr_res(asr)
        x = dec_encode
        res = True
        for blk in dec.decode:
            if res:
                x = torch.cat([x, asr_res, F0_c, N_c], dim=1)
            x = blk(x, s_dec)
            if blk.upsample_type != "none":
                res = False
        dec_decode3 = x

        gen = dec.generator
        torch.manual_seed(seed)
        f0_up = gen.f0_upsamp(F0_pred[:, None]).transpose(1, 2)
        fn = f0_up * torch.arange(1, 10, dtype=torch.float32).view(1, 1, 9)
        rad_values = (fn / 24000.0) % 1.0
        rand_ini = torch.rand(1, 9)
        rand_ini[:, 0] = 0.0
        rad_values[:, 0, :] += rand_ini
        rad_low = torch.nn.functional.interpolate(
            rad_values.transpose(1, 2), scale_factor=1.0 / 300.0, mode="linear"
        ).transpose(1, 2)
        phase_low = torch.cumsum(rad_low, dim=1) * 2.0 * torch.pi
        phase_high = torch.nn.functional.interpolate(
            phase_low.transpose(1, 2) * 300.0, scale_factor=300.0, mode="linear"
        ).transpose(1, 2)
        sines = torch.sin(phase_high) * 0.1
        uv = (f0_up > 10.0).float()
        noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0)
        sine_noise = torch.randn_like(sines)
        sine_waves = sines * uv + noise_amp * sine_noise
        har_source = gen.m_source.l_tanh(gen.m_source.l_linear(sine_waves)).transpose(1, 2).squeeze(1)
        har_spec, har_phase = gen.stft.transform(har_source)
        har = torch.cat([har_spec, har_phase], dim=1)

        x = dec_decode3
        gen_stages = []
        for i in range(gen.num_upsamples):
            x = torch.nn.functional.leaky_relu(x, negative_slope=0.1)
            x_source = gen.noise_convs[i](har)
            x_source = gen.noise_res[i](x_source, s_dec)
            x = gen.ups[i](x)
            if i == gen.num_upsamples - 1:
                x = gen.reflection_pad(x)
            x = x + x_source
            xs = None
            for j in range(gen.num_kernels):
                rb = gen.resblocks[i * gen.num_kernels + j](x, s_dec)
                xs = rb if xs is None else xs + rb
            x = xs / gen.num_kernels
            gen_stages.append(x.clone())

        x = torch.nn.functional.leaky_relu(x)
        gen_post = gen.conv_post(x)
        spec = torch.exp(gen_post[:, :11, :])
        phase = torch.sin(gen_post[:, 11:, :])
        audio = gen.stft.inverse(spec, phase).squeeze()

        fixture = {
            "input_ids": input_ids.squeeze(0).to(torch.int32).numpy(),
            "ref_s": ref_s.squeeze(0).numpy(),
            "bert_dur": bert_dur.squeeze(0).numpy(),
            "d_en": d_en.squeeze(0).numpy(),
            "d": d.squeeze(0).numpy(),
            "dur_logits": dur_logits.squeeze(0).numpy(),
            "pred_dur": pred_dur.to(torch.int32).numpy(),
            "en": en.squeeze(0).numpy(),
            "shared_out": shared_out.squeeze(0).numpy(),
            "F0_pred": F0_pred.squeeze(0).numpy(),
            "N_pred": N_pred.squeeze(0).numpy(),
            "t_en": t_en.squeeze(0).numpy(),
            "asr": asr.squeeze(0).numpy(),
            "dec_encode": dec_encode.squeeze(0).numpy(),
            "dec_decode3": dec_decode3.squeeze(0).numpy(),
            "rand_ini": rand_ini.squeeze(0).numpy(),
            "sine_noise": sine_noise.squeeze(0).numpy(),
            "har_source": har_source.squeeze(0).numpy(),
            "har": har.squeeze(0).numpy(),
            "gen_stage0": gen_stages[0].squeeze(0).numpy(),
            "gen_stage1": gen_stages[1].squeeze(0).numpy(),
            "gen_post": gen_post.squeeze(0).numpy(),
            "audio": audio.numpy(),
        }
        write_khip(out_path, fixture)
        print(
            f"Wrote fixture {out_path}: L={L}, T_frames={T_frames}, "
            f"T_har={har.shape[-1]}, audio_samples={audio.numel()} ({audio.numel()/24000:.2f}s)"
        )


def export_weights(
    out_path: str | Path | None = None,
    repo_id: str = KOKORO_REPO,
    voices_dir: str | Path | None = None,
    voices: list[str] | None = None,
    dump_fixture: str | Path | None = None,
    fixture_phonemes: str = "həlˈoʊ fɹʌm kəkˈɔːɹoʊ ˌɔn stɹˈɪks hˈeɪloʊ",
) -> Path:
    """Export folded Kokoro-82M FP32 weights into a `.khip` file without PyTorch or huggingface_hub."""
    target = Path(out_path).expanduser() if out_path else cache_dir() / "kokoro_v1_fp32.khip"
    pth_path = download_hf_file(repo_id, "kokoro-v1_0.pth", show_progress=True)
    flat_state = load_kokoro_pth_numpy(pth_path)
    weights = collect_folded_weights_numpy(flat_state)
    write_khip(target, weights)
    total_bytes = sum(a.nbytes for a in weights.values())
    print(f"Wrote {len(weights)} folded tensors ({total_bytes / (1024*1024):.2f} MiB) -> {target}")

    vlist = voices or ["af_heart"]
    if voices_dir:
        vdir = Path(voices_dir).expanduser()
        vdir.mkdir(parents=True, exist_ok=True)
        for vname in vlist:
            v = load_voice_pack(vname)
            vpath = vdir / f"{vname}.bin"
            np.ascontiguousarray(v, dtype=np.float32).tofile(vpath)
            print(f"Wrote voice {vname} {list(v.shape)} -> {vpath}")

    if dump_fixture:
        try:
            from kokoro import KModel, KPipeline
        except ImportError as exc:
            raise ImportError(
                "--dump-fixture requires PyTorch + kokoro: `pip install \"roccoro[fixture]\"`"
            ) from exc
        model = KModel(repo_id=repo_id).eval()
        pipe = KPipeline(lang_code="a", model=False, repo_id=repo_id)
        v = pipe.load_voice(vlist[0])
        dump_verification_fixture(model, v, fixture_phonemes, Path(dump_fixture).expanduser())

    return target
