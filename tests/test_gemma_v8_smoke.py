"""Gemma v8 smoke: model swap only, task frozen to 483785, both attention arms valid."""
import tempfile
import unittest
from pathlib import Path

from learner_profiling.io import ROOT, read_json
from learner_profiling.model_profiles import checkpoint_identity, profile_engine_options
from scripts import prepare_gemma_v8_smoke as smoke

GEMMA_CHECKPOINT_CONFIG = ROOT / "results/model_downloads/fourbit_review_20261005/gemma4-31b-it-qat-int4_config.json"
TASK_ONLY = ("prompt_path", "prompt_file_sha256", "prompt_files_sha256", "generation_dto_version",
             "generation_dto_schema_sha256", "stage1_input_protocol_version", "evidence_encoding",
             "compile_known_fields", "mode_specific_kw_constraints", "course_titles", "templates_path",
             "templates_file_sha256", "seed", "temperature", "top_p", "max_tokens", "thinking_token_budget",
             "max_model_len", "batch_size", "conditions", "decoding_schema_drop_keywords", "guided_backend",
             "vllm_version", "dtype", "tensor_parallel_size")


@unittest.skipUnless(
    (ROOT / smoke.PREP / "run_plan.json").is_file()
    and GEMMA_CHECKPOINT_CONFIG.is_file()
    and all(Path(p).is_file() for p in smoke.MODEL_SOURCES.values()),
    "local Gemma smoke preparation artifacts unavailable",
)
class ConfigTest(unittest.TestCase):
    def arms(self):
        return {arm: read_json(ROOT / smoke.PREP / f"{arm}.json") for arm in smoke.ARMS}

    def test_task_settings_equal_483785(self):
        task = read_json(smoke.TASK_SOURCE)
        for arm, config in self.arms().items():
            for key in TASK_ONLY:
                with self.subTest(arm=arm, key=key):
                    self.assertEqual(config.get(key), task.get(key))

    def test_model_settings_come_from_the_gemma_arm(self):
        for arm, config in self.arms().items():
            model = read_json(smoke.MODEL_SOURCES[arm])
            for key in smoke.MODEL_KEYS:
                with self.subTest(arm=arm, key=key):
                    self.assertEqual(config.get(key), model.get(key))
            self.assertEqual(config["unified_runtime"]["model_key"], "gemma4-31b-it-qat-int4")
            self.assertEqual(config["unified_runtime"]["attention_experiment"]["arm"], arm)
            self.assertEqual(config["reasoning_parser"], "gemma4")

    def test_engine_options_pass_the_profile_and_gemma_checks(self):
        model_config = read_json(GEMMA_CHECKPOINT_CONFIG)
        for arm, config in self.arms().items():
            with self.subTest(arm=arm):
                self.assertEqual(config["model_identity"], checkpoint_identity(model_config, config["model_profile"]))
                options = config["engine_options"]
                expected = profile_engine_options(model_config, config["model_profile"], options, options["max_num_seqs"])
                expected["attention_config"] = ({"backend": "TRITON_ATTN"} if arm == "gemma_triton_compat"
                                                else {"backend": "FLASHINFER", "disable_flashinfer_q_quantization": True})
                self.assertEqual(options, expected)
                self.assertEqual((options["max_num_seqs"], options["max_cudagraph_capture_size"]), (32, 32))
                self.assertEqual(options["kv_cache_dtype"], "fp8_e5m2")
        from runtime_patches.gemma_a100_vllm028.gemma_ampere_fp8_028 import validate_config
        validate_config(self.arms()["gemma_triton_compat"])
        self.assertNotIn("gemma_a100", self.arms()["gemma_flashinfer_updated"]["unified_runtime"])

    def test_messages_match_qwen_v8(self):
        """The model sees the same v8 system prompt and payload as 483785."""
        from learner_profiling.dynamic_evaluation import specialise
        from learner_profiling.dynamic_runner import generation_material
        from learner_profiling.io import read_jsonl
        from learner_profiling.v4_profile_walker import config_dto_version
        task, config = read_json(smoke.TASK_SOURCE), self.arms()["gemma_triton_compat"]
        template = next(t for t in read_jsonl(ROOT / task["templates_path"]) if t["annotation_item"] == "DY001_W1")
        request = specialise(template, "dynamic_llm", None, None)
        built = [generation_material(request, ROOT / c["prompt_path"], compile_known_fields=True,
                                     course_titles=c["course_titles"], dto_version=config_dto_version(c))
                 for c in (task, config)]
        self.assertEqual(built[0], built[1])

    def test_plan_and_frozen_inputs(self):
        plan = read_json(ROOT / smoke.PREP / "run_plan.json")
        self.assertEqual(plan["sequences"], [f"DY{n:03d}" for n in range(1, 33)])
        self.assertEqual(plan["max_num_seqs"], 32)
        # The smoke (job 483972) froze its code at an earlier commit; it verifies there, not on later code.
        with tempfile.TemporaryDirectory():
            with self.assertRaises(ValueError):
                smoke.prepare()


if __name__ == "__main__":
    unittest.main()
