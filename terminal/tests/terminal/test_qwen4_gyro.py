"""Qwen4-35B-A3B Agention Gyro trellis GGUF integration: verified HF pins, zero-copy direct_pack,
in-file blk.40 MTP, Q8_0 PLE pairing, engine/app version gates, and no family-tag collision."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import qwen4_family as F  # noqa: E402
from strata_control import qwen4_fit  # noqa: E402

EXPECTED = {
    "Agention-Gyro-M": ("Qwen4-35B-A3B-Gyro-M-noPLE.gguf", 12_194_528_352, "797491ab0590d1dceb95b6000956de51564a3c755fffd1bbfe9e4a3962efedfd"),
    "Agention-Gyro-M-fast": ("Qwen4-35B-A3B-Gyro-M-fast-noPLE.gguf", 11_422_104_672, "006fd77c56cbfbcbbf437f88b8f1c8b22752dae14493c95418d362a181a8a8a4"),
    "Agention-Gyro-L": ("Qwen4-35B-A3B-Gyro-L-noPLE.gguf", 16_892_148_832, "961fdafd975c5c71917687e5a2e42540d04c44c4888d968dfad70b434d1b8724"),
    "Agention-Gyro-L-fast": ("Qwen4-35B-A3B-Gyro-L-fast-noPLE.gguf", 16_119_725_152, "6e8686be9788dc389834053fcdc8ce2bcd6e641255d210cba9ebc8376c051bb1"),
}


class Qwen4GyroCatalog(unittest.TestCase):
    def test_pins_and_direct_pack_contract(self):
        self.assertEqual(F.GYRO_BUILDS, tuple(EXPECTED))
        self.assertEqual(F.GYRO_REPO, "agentionai/Qwen4-35B-A3B-Gyro-GGUF")
        self.assertRegex(F.GYRO_REVISION, r"^[0-9a-f]{40}$")
        self.assertEqual(qwen4_fit.GGUF_QUANT_NAMES, F.GGUF_BUILDS)
        for b, (fname, size, sha) in EXPECTED.items():
            self.assertIn(b, F.GGUF_BUILDS)
            self.assertTrue(F.is_gyro_build(b))
            self.assertFalse(F.is_gsq_build(b))
            self.assertTrue(F.gguf_direct_pack(b))
            self.assertTrue(F.gguf_mtp_in_file(b))
            self.assertEqual(F.gguf_ple_kind(b), "Q8_0")
            self.assertEqual(F.gguf_trunk_view(b), fname)
            self.assertEqual(F.build_of_gguf_file(f"/models/{fname}"), b)
            self.assertEqual(F.gguf_source(b, "shard1"), (F.GYRO_REPO, F.GYRO_REVISION))
            self.assertEqual(F.gguf_source(b, "shard2"), (F.GGUF_REPO, F.GGUF_REVISION))
            row = F.GGUF_QUANTS[b]
            self.assertEqual(row["shard1"], (fname, size, sha))
            self.assertEqual(row["remote"], fname)
            self.assertIn(b, F.BUILD_ABOUT)
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha))

    def test_version_gates_and_offering(self):
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.92"):
            for be in ("cuda", "hip", "sycl", "metal"):
                for b in F.GYRO_BUILDS:
                    self.assertIsNone(F.gsq_hidden(b, be), (b, be))
                self.assertTrue(set(F.GYRO_BUILDS) <= set(F.offered_builds(be)), be)
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.91"):
            for b in F.GYRO_BUILDS:
                self.assertIn("0.1.92", F.gsq_hidden(b, "hip"))
        with mock.patch.object(F, "installed_engine_version", lambda components=None: None), \
                mock.patch.dict("os.environ", {"STRATA_APP_VERSION": "0.2.39"}):
            for b in F.GYRO_BUILDS:
                self.assertIn("0.2.40", F.gsq_hidden(b, "cuda"))


if __name__ == "__main__":
    unittest.main()
