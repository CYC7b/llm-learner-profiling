"""Small package/receipt checks; full Gold100 closure lives in tests/integration/check_gold100_pipeline.py."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from learner_profiling import dynamic_offline as offline
from learner_profiling.dynamic_synthetic import PROMPT, prompt_texts
from learner_profiling.io import ROOT


class PackageCheckTest(unittest.TestCase):
    def package(self, drop=(), missing=None, extra=None):
        base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        root = base / "package"
        recorded = []
        for name in offline.IMPLEMENTATION:
            if name in drop:
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"# {name}\n", encoding="utf-8")
            recorded.append(name)
        if missing:
            (root / missing).unlink()
        if extra:
            (root / extra).parent.mkdir(parents=True, exist_ok=True)
            (root / extra).write_text("not recorded\n", encoding="utf-8")
        (root / "PACKAGE_MANIFEST.json").write_text(
            json.dumps({"files": recorded, "design_status": "test"}), encoding="utf-8")
        return offline.check_package(root)


    def test_documentation_alone_never_makes_the_package_ready(self):
        result = self.package(drop=("learner_profiling/dynamic_runner.py",))
        self.assertFalse(result["package_ready"])
        self.assertFalse(result["implementation_present"])
        self.assertTrue(any("implementation not delivered" in reason for reason in result["blocking"]))

    def test_a_listed_file_that_is_missing_blocks_release(self):
        result = self.package(missing="learner_profiling/dynamic_metrics.py")
        self.assertFalse(result["package_ready"])
        self.assertTrue(any("manifest missing" in reason for reason in result["blocking"]))

    def test_a_file_the_manifest_never_recorded_blocks_release(self):
        result = self.package(extra="learner_profiling/sneaked_in.py")
        self.assertFalse(result["package_ready"])
        self.assertEqual(result["unlisted"], ["learner_profiling/sneaked_in.py"])


class ReceiptTest(unittest.TestCase):
    def receipt(self, **overrides):
        return {"kind": "dynamic_synthetic_receipt", "contract_family": "learner_profile_v4",
                "passed": True, "simulated": False, "prompt_files": prompt_texts(PROMPT), **overrides}

    def test_a_receipt_for_the_dynamic_contract_and_prompt_is_accepted(self):
        self.assertEqual(offline.check_receipt(self.receipt()), self.receipt())

    def test_a_v3_era_receipt_cannot_unlock_the_dynamic_contract(self):
        for kind in offline.LEGACY_RECEIPT_KINDS:
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "v3 contract family"):
                    offline.check_receipt(self.receipt(kind=kind))

    def test_a_receipt_without_the_declared_contract_family_is_refused(self):
        for family in (None, "learner_profile_v3", ""):
            with self.subTest(family=family):
                with self.assertRaisesRegex(ValueError, "contract family"):
                    offline.check_receipt(self.receipt(contract_family=family))

    def test_a_receipt_freezing_a_historical_calibration_prompt_is_refused(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "clean_profiler_calibration_v8.md"
            legacy.write_text("# Historical v3 single-window calibration prompt\n", encoding="utf-8")
            with patch.object(offline, "LEGACY_PROMPTS", (legacy,)):
                with self.assertRaisesRegex(ValueError, "historical calibration prompt"):
                    offline.check_receipt(self.receipt(prompt_files=prompt_texts(legacy)))
                self.assertIn(prompt_texts(legacy), offline.legacy_prompt_texts())

    def test_a_receipt_for_another_prompt_or_a_failure_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not match the dynamic prompt"):
            offline.check_receipt(self.receipt(prompt_files={"index": "another prompt"}))
        with self.assertRaisesRegex(ValueError, "does not record a pass"):
            offline.check_receipt(self.receipt(passed=False))
        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            offline.check_receipt("passed")


if __name__ == "__main__":
    unittest.main()
