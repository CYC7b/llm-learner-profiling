"""Gemma FlashInfer nvcc smoke: 484781's arm plus only the pinned wrapper that drops --compress-mode=size."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from learner_profiling.io import ROOT, read_json
from scripts import prepare_gemma_fi071_nvcc_smoke as smoke


@unittest.skipUnless(
    (ROOT / smoke.PREP / f"{smoke.ARM}.json").is_file() and Path(smoke.SOURCE).is_file(),
    "local Gemma FlashInfer nvcc smoke preparation artifacts unavailable",
)
class ConfigTest(unittest.TestCase):
    def test_only_arm_identity_and_wrapper_change(self):
        config, source = read_json(ROOT / smoke.PREP / f"{smoke.ARM}.json"), read_json(smoke.SOURCE)
        changed = {k for k in set(config) | set(source) if config.get(k) != source.get(k)}
        self.assertEqual(changed, {"experiment_revision", "run_id", "unified_runtime"})
        experiment = dict(config["unified_runtime"]["attention_experiment"])
        wrapper = experiment.pop("nvcc_wrapper")
        self.assertEqual({**source["unified_runtime"]["attention_experiment"], "arm": smoke.ARM}, experiment)
        self.assertEqual((wrapper["path"], wrapper["drops"]), (str(smoke.WRAPPER), ["--compress-mode=size"]))

    def test_frozen(self):
        # The smoke (job 485122) froze its code at 95433ea; it verifies there, not on later code.
        with self.assertRaises(ValueError):
            smoke.prepare()


class WrapperTest(unittest.TestCase):
    def test_drops_only_compress_mode_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "bin/nvcc"
            fake.parent.mkdir()
            fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
            fake.chmod(0o755)
            env = {**os.environ, "CUDA_HOME": tmp, "FLASHINFER_NVCC_STRIP_LOG": str(Path(tmp) / "log")}
            args = ["-O3", "-Xfatbin=-compress-all", "--compress-mode=size", "-DX=a b", "--compress-mode=default"]
            out = subprocess.run([str(ROOT / smoke.WRAPPER), *args], env=env, capture_output=True, text=True, check=True)
            self.assertEqual(out.stdout.splitlines(), [a for a in args if a != "--compress-mode=size"])
            self.assertEqual((Path(tmp) / "log").read_text(), "stripped\n")
        self.assertTrue(os.access(ROOT / smoke.WRAPPER, os.X_OK))


if __name__ == "__main__":
    unittest.main()
