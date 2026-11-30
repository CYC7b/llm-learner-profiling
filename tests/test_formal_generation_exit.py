"""The formal launcher ends a generation process that hangs after durably finishing (smoke 485392)."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.launch_formal_async_repeats import generation_finished, run_generation


def child(code):
    return [sys.executable, "-c", code]


class RunGenerationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.summary = Path(self.tmp.name) / "generation_summary.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, **report):
        return f"import json; open({str(self.summary)!r}, 'w').write(json.dumps({report!r}))"

    def test_clean_exit(self):
        self.assertEqual(run_generation(child("pass"), None, self.summary, grace=1, poll=0.1),
                         {"forced_exit_after_complete": False})

    def test_failure_propagates(self):
        with self.assertRaises(subprocess.CalledProcessError):
            run_generation(child("raise SystemExit(3)"), None, self.summary, grace=1, poll=0.1)

    def test_hang_after_complete_summary_is_ended(self):
        code = self.write(complete=True, engine_shutdown=True) + "; import time; time.sleep(600)"
        started = time.monotonic()
        result = run_generation(child(code), None, self.summary, grace=1, poll=0.1)
        self.assertEqual(result, {"forced_exit_after_complete": True})
        self.assertLess(time.monotonic() - started, 30)

    def test_hang_also_ends_children_in_the_group(self):
        code = (self.write(complete=True, engine_shutdown=True)
                + "; import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)']);"
                  f" open({str(self.summary)+'.pid'!r}, 'w').write(str(p.pid)); time.sleep(600)")
        run_generation(child(code), None, self.summary, grace=1, poll=0.1)
        pid = int(Path(str(self.summary) + ".pid").read_text())
        time.sleep(0.5)
        self.assertFalse(Path(f"/proc/{pid}").exists() and "Z" not in Path(f"/proc/{pid}/stat").read_text().split()[2])

    def test_incomplete_or_engine_still_up_is_not_ended(self):
        for report in ({"complete": True, "engine_shutdown": False}, {"complete": False, "engine_shutdown": True}):
            with self.subTest(report=report):
                code = self.write(**report) + "; import time; time.sleep(2)"
                self.assertEqual(run_generation(child(code), None, self.summary, grace=0.2, poll=0.1),
                                 {"forced_exit_after_complete": False})

    def test_generation_finished_reads_only_a_complete_shut_down_report(self):
        self.assertFalse(generation_finished(self.summary))
        self.summary.write_text("{not json")
        self.assertFalse(generation_finished(self.summary))
        self.summary.write_text(json.dumps({"complete": True, "engine_shutdown": True}))
        self.assertTrue(generation_finished(self.summary))

    def test_generation_entry_loads_real_template_file_before_starting_engine(self):
        from scripts import run_formal_async_repeats as entry
        from learner_profiling.io import write_json, write_jsonl
        for override in (False, True):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                prep = root/"prep"
                config = {"workload": "rq3_w1", "rq3_execution": {"formal_ready": True},
                          "templates_path": "full.jsonl"}
                write_jsonl(root/"full.jsonl", [{"source": "full"}])
                if override:
                    config["generation_templates_path"] = "generation.jsonl"
                    write_jsonl(root/"generation.jsonl", [{"source": "generation"}])
                write_json(prep/"runtime_config.json", config)
                write_json(prep/"cpu_preflight.json", {"passed": True, "runtime_settings": "fp"})
                write_json(prep/"run_plan.json", {"output": "output"})
                seen = []
                async def fake_generation(config, templates, output, **kwargs):
                    seen.extend(templates)
                    return {"complete": False}
                with patch.object(entry, "ROOT", root), patch.object(entry, "verify"), \
                     patch.object(entry, "generate_five", side_effect=fake_generation), \
                     patch("learner_profiling.synthetic.runtime_settings", return_value="fp"), \
                     patch.dict("os.environ", {"FORMAL_PROFILING_AUTHORIZATION": "test"}), \
                     patch.object(sys, "argv", ["run", "--preparation", str(prep)]):
                    entry.main()
                self.assertEqual(seen, [{"source": "generation" if override else "full"}])


if __name__ == "__main__":
    unittest.main()
