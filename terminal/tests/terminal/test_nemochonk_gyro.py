"""NemoChonk-Nano-95B-A7B Agention Gyro trellis GGUF integration: verified HF pins,
compact closed-loop trunk + Q6_K RAM embeddings + trellis MoE residency math, unified ncx flags,
sources resolution, and serve layer parity."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sparse_sized import sparse_sized

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import nemochonk_kind as K  # noqa: E402
from strata_control import nemochonk_family as F  # noqa: E402
from strata_control import nemochonk_fit as N  # noqa: E402

RTX5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}
RTX4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "arch": "89", "vram_gb": 23.5}
STRIX_HALO = {"index": 0, "name": "AMD Radeon 8060S", "arch": "gfx1151", "uma": True}

EXPECTED = {
    "Gyro-M-Fast": (
        "NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf",
        27_433_859_552,
        "9e396ca74550438af8dccd9d83a289069b014f4eb7f125ef23521a2ebc7f9e8c",
        2.60,
        0.62,
        22.31,
    ),
    "Gyro-S": (
        "NemoChonk-Nano-95B-A7B-Gyro-S.gguf",
        23_206_001_120,
        "74f5f6fdc824ec2a5b07feb4f29644374f7de3b992f9c103a8313f45d1cfbed1",
        2.60,
        0.62,
        18.39,
    ),
}


class NemoChonkGyroCatalog(unittest.TestCase):
    def test_verified_pins_layout_and_sources(self):
        self.assertEqual(F.GYRO_BUILDS, ("Gyro-M-Fast", "Gyro-S"))
        self.assertTrue(F.gyro_released())
        self.assertTrue(F.gyro_shown(env={}))
        self.assertTrue(set(F.GYRO_BUILDS) <= set(F.offered_builds(env={})))
        srcs = F.gyro_sources(env={})
        self.assertEqual(len(srcs), 1)
        self.assertIn(F.GYRO_HF_REPO, srcs[0]["base"])
        self.assertIn(F.GYRO_HF_REVISION, srcs[0]["base"])

        for b, (fname, size_b, sha, trunk, embd, moe) in EXPECTED.items():
            self.assertTrue(F.is_gyro_build(b))
            self.assertFalse(F.is_gsqrco_build(b))
            self.assertEqual(F.build_file(b), fname)
            self.assertEqual(F.size_of(fname), size_b)
            self.assertEqual(F.sha256_of(fname), sha)
            self.assertEqual(F.build_of_file(f"/models/{fname}"), b)
            self.assertEqual(F.build_of_model_name(F.model_key(b)), b)
            self.assertTrue(F.is_gyro_path(f"/models/{fname}"))
            self.assertTrue(F.is_ncx_model_path(f"/models/{fname}"))
            self.assertIs(N.engine_flags(f"/models/{fname}"), N.PACK_ENGINE_FLAGS)
            self.assertEqual(N.trunk_gib(b), trunk)
            self.assertEqual(N.embd_ram_gib(b), embd)
            self.assertEqual(N.experts_gib(b), moe)
            self.assertEqual(N.section2_gib(b), 0.0)
            self.assertEqual(F.sources_for_file(fname, env={}), srcs)
            self.assertEqual(F.urls_for(fname, srcs[0]), [f"{srcs[0]['base']}/{fname}"])
            self.assertIn(b, F.BUILD_ABOUT)

    def test_fit_residency_and_ncx_launch_args(self):
        # Gyro-M-Fast (22.31 GiB MoE + 2.60 GiB trunk) fits 100% in VRAM on a 32 GB card!
        p32 = N.plan("Gyro-M-Fast", [32.0], 64.0, vision=False)
        self.assertTrue(p32["fits"])
        self.assertEqual(p32["resident_pct"], 100.0)
        self.assertEqual(p32["tier"], "vram")

        # Gyro-S (18.39 GiB MoE + 2.60 GiB trunk) fits >90% in VRAM on a 24 GB card!
        p24 = N.plan("Gyro-S", [24.0], 64.0, vision=False)
        self.assertTrue(p24["fits"])
        self.assertGreaterEqual(p24["resident_pct"], 90.0)

        out = N.launch_plan("Gyro-M-Fast", [RTX5090], 64.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        self.assertEqual(out["engine"], "ncx")
        self.assertIn("--dmtp5", out["args"])
        self.assertIn("--vision", out["args"])
        self.assertNotIn("--promote", out["args"])

    def test_local_discovery_and_serve_layer(self):
        for mid in ("nemochonk-gyro-m-fast", "nemochonk-gyro-s", "nemochonk-nano-95b-a7b-gyro-m-fast", "nemochonk-nano-95b-a7b-gyro-s"):
            self.assertIn(mid, K.MODEL_IDS)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p = d / F.GYRO_MODEL_FILES["Gyro-M-Fast"]
            with open(p, "wb") as f:
                sparse_sized(f, F.GYRO_FILES[p.name][0])
            self.assertEqual(set(F.local_gyro_files(d)), {p.name})
            self.assertEqual(F.local_model_in(d), p)
        with mock.patch.object(K, "_ram_now", return_value=(64.0, 60.0)), \
                mock.patch.object(K, "_card_gib", return_value=31.4), \
                mock.patch.object(K, "_lead_card", return_value={"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090"}):
            got = K.engine_args({"arch": "nemochonk", "args": ["--model", "/m/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf", "--ctx", "131072"]}, announce=False)
        self.assertEqual(float(got[got.index("--ram-gib") + 1]), 22.31)


if __name__ == "__main__":
    unittest.main()
