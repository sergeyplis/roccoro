import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import wave
import zipfile

import numpy as np

import roccoro
from roccoro import cli


class _DummyToken:
    def __init__(self, phonemes: str, whitespace: str = " "):
        self.phonemes = phonemes
        self.whitespace = whitespace


class TestRoccoro(unittest.TestCase):
    def test_import_is_torch_and_ort_free(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("onnxruntime", sys.modules)
        self.assertNotIn("kokoro", sys.modules)
        self.assertNotIn("huggingface_hub", sys.modules)
        self.assertNotIn("phonemizer", sys.modules)

    def test_ctypes_espeak_ipa_conversion(self):
        from roccoro.engine import _CtypesEspeakFallback

        self.assertEqual(_CtypesEspeakFallback.convert_ipa("ɹəkˈɔːɹo^ʊ", british=False), "ɹəkˈɔɹO")
        self.assertEqual(_CtypesEspeakFallback.convert_ipa("mˈʌmbl\u0329bˌiː", british=False), "mˈʌmbᵊlbˌi")
        self.assertEqual(_CtypesEspeakFallback.convert_ipa("stɹˈɪks", british=False), "stɹˈɪks")

    def test_normalize_text_fixes_curly_apostrophes_and_preserves_quotes(self):
        self.assertEqual(
            roccoro.normalize_text("Darwin\u2019s theory didn\u2019t fail customers\u2019 read\u2011write tests."),
            "Darwin's theory didn't fail customers' read-write tests.",
        )
        # Paired single quotes remain intact
        self.assertEqual(roccoro.normalize_text("\u2018dogs\u2019 and \u2018hello\u2019"), "\u2018dogs\u2019 and \u2018hello\u2019")

    def test_phonemes_to_token_ids(self):
        ids = roccoro.phonemes_to_token_ids("həlˈoʊ", roccoro.BUILTIN_KOKORO_VOCAB)
        self.assertEqual(ids[0], 0)
        self.assertEqual(ids[-1], 0)
        self.assertGreater(len(ids), 2)
        self.assertEqual(roccoro.phonemes_to_token_ids("", roccoro.BUILTIN_KOKORO_VOCAB), [])
        self.assertEqual(roccoro.phonemes_to_token_ids("@@@", roccoro.BUILTIN_KOKORO_VOCAB), [])
        long_ids = roccoro.phonemes_to_token_ids("a" * 600, roccoro.BUILTIN_KOKORO_VOCAB)
        self.assertEqual(len(long_ids), 512)

    def test_request_and_response_framing(self):
        s0 = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        s1 = np.linspace(1.0, -1.0, 256, dtype=np.float32)
        frame = roccoro.encode_request_frame(
            [[0, 50, 83, 0], [0, 43, 0]],
            [s0, s1],
            speed=1.1,
            max_batch=16,
            base_seed=99,
        )
        magic, n, speed, mb = struct.unpack_from("<IIfI", frame, 0)
        self.assertEqual(magic, roccoro.MAGIC_REQ)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(speed, 1.1, places=5)
        self.assertEqual(mb, 16)

        w0 = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        w1 = np.array([0.5], dtype=np.float32)
        resp_bytes = (
            struct.pack("<II", roccoro.MAGIC_RESP, 2)
            + struct.pack("<I", len(w0)) + w0.tobytes()
            + struct.pack("<I", len(w1)) + w1.tobytes()
        )
        decoded = roccoro.decode_response_frame(io.BytesIO(resp_bytes))
        self.assertEqual(len(decoded), 2)
        np.testing.assert_allclose(decoded[0], w0)
        np.testing.assert_allclose(decoded[1], w1)

    def test_torch_free_voice_loading_bin_pt_and_blend(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            arr_a = np.arange(4 * 256, dtype=np.float32).reshape(4, 256)
            arr_b = (arr_a + 10.0).astype(np.float32)

            bin_p = td_p / "voice_a.bin"
            arr_a.tofile(bin_p)
            np.testing.assert_array_equal(roccoro.load_voice_pack(str(bin_p)), arr_a)

            pt_p = td_p / "voice_b.pt"
            with zipfile.ZipFile(pt_p, "w") as zf:
                zf.writestr("voice_b/data/0", arr_b.astype("<f4").tobytes())
            np.testing.assert_array_equal(roccoro.load_voice_pack(str(pt_p)), arr_b)

            blended = roccoro.load_voice_pack(f"{bin_p},{pt_p}")
            np.testing.assert_allclose(blended, (arr_a + arr_b) / 2.0)

    def test_misaki_en_tokenize_splits_over_510(self):
        g2p = object.__new__(roccoro.MisakiG2P)
        tokens = [_DummyToken("a" * 100, " ") for _ in range(4)]
        tokens.append(_DummyToken(".", " "))
        tokens.extend([_DummyToken("b" * 100, " ") for _ in range(3)])
        chunks = g2p._en_tokenize(tokens)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= 510 for c in chunks))
        self.assertTrue(chunks[0].endswith("."))

    def test_write_wav_writes_24khz_pcm16(self):
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "test.wav"
            samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
            roccoro.write_wav(wav_p, samples)
            with wave.open(str(wav_p), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 24_000)
                self.assertEqual(wf.getnframes(), 5)

    def test_env_discovery_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_bin = td_p / "roccoro-engine"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_w = td_p / "kokoro_v1_fp32.khip"
            fake_w.write_bytes(b"KHIP")
            with mock.patch.dict(
                os.environ,
                {"ROCCORO_BIN": str(fake_bin), "ROCCORO_WEIGHTS": str(fake_w)},
            ):
                self.assertEqual(roccoro.find_engine_binary(), fake_bin)
                self.assertEqual(roccoro.find_weights(), fake_w)

    def test_cli_help_version_and_info(self):
        self.assertEqual(cli.main(["--help"]), 0)
        self.assertEqual(cli.main(["--version"]), 0)
        self.assertEqual(cli.main(["info"]), 0)

    def test_numpy_weight_norm_folding_and_khip_write(self):
        from roccoro.export import collect_folded_weights_numpy, write_khip

        v = np.array([[[3.0, 4.0]], [[0.0, 2.0]]], dtype=np.float32)  # norms: 5.0, 2.0
        g = np.array([[[10.0]], [[6.0]]], dtype=np.float32)
        state = {
            "decoder.conv.weight_v": v,
            "decoder.conv.weight_g": g,
            "decoder.conv.bias": np.array([0.5, -0.5], dtype=np.float32),
            "bert.pooler.dense.weight": np.ones((2, 2), dtype=np.float32),
            "decoder.adain1.norm.weight": np.ones((2,), dtype=np.float32),
            "decoder.adain1.norm.bias": np.zeros((2,), dtype=np.float32),
        }
        folded = collect_folded_weights_numpy(state)
        self.assertEqual(set(folded.keys()), {"decoder.conv.weight", "decoder.conv.bias"})
        expected = np.array([[[6.0, 8.0]], [[0.0, 6.0]]], dtype=np.float32)
        np.testing.assert_allclose(folded["decoder.conv.weight"], expected, rtol=1e-6)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "test.khip"
            write_khip(out, folded)
            raw = out.read_bytes()
            self.assertEqual(raw[:4], b"KHIP")
            self.assertGreater(len(raw), 16 + 2 * 168)

    def test_default_arena_mb_and_stderr_surfaced_on_eof(self):
        import inspect

        sig = inspect.signature(roccoro.KokoroEngine.__init__)
        self.assertGreaterEqual(sig.parameters["arena_mb"].default, 768)

        eng = object.__new__(roccoro.KokoroEngine)
        eng.max_batch = 32
        eng.wave_size = 64
        eng._seed_counter = 1
        eng.vocab = roccoro.BUILTIN_KOKORO_VOCAB
        eng.pack_np = np.zeros((510, 256), dtype=np.float32)

        class _DeadProc:
            def __init__(self):
                self._rc = None
                self.stdin = io.BytesIO()
                self.stdout = io.BytesIO(b"")  # immediate EOF
                self.stderr = io.BytesIO(b"kokoro_hip_cli error: arena OOM (f16): need 453 MiB, cap 448 MiB\n")

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                self._rc = 1
                return 1

        eng._proc = _DeadProc()
        with self.assertRaisesRegex(RuntimeError, r"(?s)code=1.*arena OOM \(f16\): need 453 MiB"):
            eng.synthesize_phonemes(["həlO"], show_progress=False)

    def test_patch_lexicon_fixes_corrupted_misaki_entries(self):
        class _Lex:
            def __init__(self):
                self.golds = {
                    "imagines": "ɪmˈAʤənˌiz",
                    "Imagines": "ɪmˈAʤənˌiz",
                    "paralyzes": "pəɹˈæləsiz",
                    "dives": "dˈIvˌiz",
                }
                self.silvers = {"dives": "dˈIvˌiz", "Dives": "dˈIvˌiz"}

        lex_us = _Lex()
        roccoro.MisakiG2P._patch_lexicon(lex_us, british=False)
        self.assertEqual(lex_us.golds["imagines"], "ɪmˈæʤənz")
        self.assertEqual(lex_us.golds["Imagines"], "ɪmˈæʤənz")
        self.assertEqual(lex_us.golds["paralyzes"], "pˈɛɹəlˌIzəz")
        self.assertEqual(lex_us.golds["dives"], "dˈIvz")
        self.assertEqual(lex_us.silvers["dives"], "dˈIvz")
        self.assertEqual(lex_us.silvers["Dives"], "dˈIvz")

        lex_uk = _Lex()
        roccoro.MisakiG2P._patch_lexicon(lex_uk, british=True)
        self.assertEqual(lex_uk.golds["imagines"], "ɪmˈaʤɪnz")
        self.assertEqual(lex_uk.golds["paralyzes"], "pˈaɹəlIzɪz")
        self.assertEqual(lex_uk.golds["dives"], "dˈIvz")


if __name__ == "__main__":
    unittest.main()
