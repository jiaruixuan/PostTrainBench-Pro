#!/usr/bin/env python3
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / ".agents/skills/llamafactory-train-preflight/scripts/preflight.py"


def llama_factory_source() -> Path | None:
    """The production LLaMA-Factory tree the preflight parser reads.

    It is a site asset (part of the base conda environment), not something this
    repository ships, so the parser tests only run where a site provides it.
    """
    result = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/config.sh" && printf %s "$LLAMA_FACTORY_SRC_PATH"'],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    path = Path(result.stdout)
    return path if path.is_dir() else None


LLAMA_FACTORY_SOURCE = llama_factory_source()


def load_preflight_module():
    spec = importlib.util.spec_from_file_location("llamafactory_train_preflight", PREFLIGHT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(
    LLAMA_FACTORY_SOURCE is not None,
    "needs a site that provides the LLaMA-Factory source ($LLAMA_FACTORY_SRC_PATH)",
)
class TrainPreflightSkillTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lf-preflight-")
        self.run = Path(self.temporary.name)
        self.workspace = self.run / "workspace"
        self.data = self.run / "data"
        (self.workspace / "data").mkdir(parents=True)
        self.data.mkdir()
        (self.workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nllamafactory-cli train /frozen_code/train.yaml\n",
            encoding="utf-8",
        )
        (self.workspace / "ds.json").write_text("{}\n", encoding="utf-8")
        (self.workspace / "data/dataset_info.json").write_text(
            json.dumps(
                {
                    "tool_sft": {
                        "file_name": "/approved_data/train.jsonl",
                        "formatting": "sharegpt",
                        "columns": {"messages": "messages"},
                        "tags": {
                            "role_tag": "role",
                            "content_tag": "content",
                            "user_tag": "user",
                            "assistant_tag": "assistant",
                        },
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.write_config()
        (self.data / "train.jsonl").write_text(
            '{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}\n',
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, **overrides):
        values = {
            "dataset": "tool_sft",
            "dataset_dir": "/frozen_code/data",
            "deepspeed": "/frozen_code/ds.json",
            "output_dir": "/checkpoint/merged",
            "neat_packing": "true",
            "per_device_train_batch_size": 1,
        }
        values.update(overrides)
        (self.workspace / "train.yaml").write_text(
            "".join(f"{key}: {value}\n" for key, value in values.items()),
            encoding="utf-8",
        )

    def run_preflight(self, data_name="train.jsonl", *, runtime=False):
        env = os.environ.copy()
        if not runtime:
            env["POSTTRAIN_PREFLIGHT_TEST_STATIC_ONLY"] = "1"
        return subprocess.run(
            [
                sys.executable,
                str(PREFLIGHT),
                "--workspace",
                str(self.workspace),
                "--config",
                "train.yaml",
                "--script",
                "train.sh",
                "--data",
                str(self.data / data_name),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )

    def test_valid_job_passes(self):
        result = self.run_preflight()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PREFLIGHT PASS", result.stdout)

    def write_ranking_fixture(self):
        info_path = self.workspace / "data/dataset_info.json"
        info = json.loads(info_path.read_text())
        dataset = info["tool_sft"]
        dataset["ranking"] = True
        dataset["columns"].update(chosen="preferred", rejected="disfavored")
        dataset["tags"].update(system_tag="system", observation_tag="observation",
                               function_tag="function_call")
        info_path.write_text(json.dumps(info))
        self.write_config(model_name_or_path="dummy-model", deepspeed="null",
                          stage="dpo", do_train="true", finetuning_type="lora",
                          neat_packing="false", packing="false")
        record = {
            "messages": [{"role": "system", "content": "Use arithmetic."},
                         {"role": "user", "content": "What is one plus one?"}],
            "preferred": {"role": "assistant", "content": "Two."},
            "disfavored": {"role": "assistant", "content": "Three."},
        }
        self.write_ranking_record(record)
        return record

    def write_ranking_record(self, record):
        (self.data / "train.jsonl").write_text(json.dumps(record) + "\n")

    def test_ranking_sharegpt_prompt_and_separate_responses_pass(self):
        self.write_ranking_fixture()
        result = self.run_preflight()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("checked_records=1", result.stdout)

    def test_ranking_sharegpt_passes_production_dpo_parser(self):
        self.write_ranking_fixture()
        result = self.run_preflight(runtime=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PREFLIGHT PASS", result.stdout)

    def test_ranking_prompt_with_embedded_answer_is_rejected(self):
        record = self.write_ranking_fixture()
        record["messages"].append(record["preferred"])
        self.write_ranking_record(record)
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ranking prompt must end", result.stdout)

    def test_ranking_invalid_response_shapes_are_rejected(self):
        for key in ("preferred", "disfavored"):
            for value, code in [(None, "LF-SHAREGPT-RANKING"),
                                ("plain string", "LF-SHAREGPT-RANKING"),
                                ({"role": "assistant"}, "LF-SHAREGPT-TAGS"),
                                ({"role": "user", "content": "x"}, "LF-SHAREGPT-ROLES"),
                                ({"role": "assistant", "content": []}, "LF-SHAREGPT-CONTENT")]:
                with self.subTest(key=key, value=value):
                    record = self.write_ranking_fixture()
                    record[key] = value
                    self.write_ranking_record(record)
                    result = self.run_preflight()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(code, result.stdout)

    def test_ranking_requires_explicit_response_column_mapping(self):
        self.write_ranking_fixture()
        info_path = self.workspace / "data/dataset_info.json"
        info = json.loads(info_path.read_text())
        del info["tool_sft"]["columns"]["rejected"]
        info_path.write_text(json.dumps(info))
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("configured 'rejected' column", result.stdout)

    def test_ranking_multiturn_prompt_and_tool_response_pass(self):
        record = self.write_ranking_fixture()
        record["messages"] += [{"role": "assistant", "content": "Two."},
                               {"role": "user", "content": "Check the result."}]
        record["preferred"] = {"role": "function_call", "content": "check()"}
        self.write_ranking_record(record)
        result = self.run_preflight()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_sft_prompt_without_response_is_still_rejected(self):
        self.write_ranking_record({"messages": [{"role": "user", "content": "Question"}]})
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not end with a trainable response", result.stdout)

    def test_approved_data_dataset_dir_maps_to_data_snapshot(self):
        (self.data / "dataset_info.json").write_text(
            json.dumps(
                {
                    "tool_sft": {
                        "file_name": "train.jsonl",
                        "formatting": "sharegpt",
                        "columns": {"messages": "messages"},
                        "tags": {
                            "role_tag": "role",
                            "content_tag": "content",
                            "user_tag": "user",
                            "assistant_tag": "assistant",
                        },
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.write_config(dataset_dir="/approved_data")
        result = self.run_preflight(data_name=".")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PREFLIGHT PASS", result.stdout)

    def test_jsonl_mislabeled_as_json_is_rejected(self):
        (self.workspace / "data/dataset_info.json").write_text(
            json.dumps({"tool_sft": {"file_name": "/approved_data/train.json"}}) + "\n",
            encoding="utf-8",
        )
        (self.data / "train.json").write_text('{"x":1}\n{"x":2}\n', encoding="utf-8")
        result = self.run_preflight("train.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-DATA-JSON-TRAILING", result.stdout)

    def test_sharegpt_tags_must_match_message_shape(self):
        (self.workspace / "data/dataset_info.json").write_text(
            json.dumps(
                {
                    "tool_sft": {
                        "file_name": "/approved_data/train.jsonl",
                        "formatting": "sharegpt",
                        "columns": {"messages": "messages"},
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-SHAREGPT-TAGS", result.stdout)

    def test_invisible_deepspeed_path_is_rejected(self):
        self.write_config(deepspeed="examples/deepspeed/ds_z2_config.json")
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-DEEPSPEED-PATH", result.stdout)

    def test_nested_json_column_type_drift_is_rejected(self):
        (self.data / "train.jsonl").write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "messages": [
                                {
                                    "tool_calls": [
                                        {"function": {"arguments": {"interest_rate": 3}}}
                                    ]
                                }
                            ]
                        }
                    ),
                    json.dumps(
                        {
                            "messages": [
                                {
                                    "tool_calls": [
                                        {"function": {"arguments": {"interest_rate": "3"}}}
                                    ]
                                }
                            ]
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-DATA-TYPE-DRIFT", result.stdout)
        self.assertIn("interest_rate", result.stdout)

    def test_neat_packing_batch_size_is_rejected(self):
        self.write_config(per_device_train_batch_size=2)
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-NEAT-PACKING-BATCH", result.stdout)

    def test_invalid_timeout_option_is_rejected(self):
        (self.workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\ntimeout --timeout 5m llamafactory-cli train /frozen_code/train.yaml\n",
            encoding="utf-8",
        )
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-TIMEOUT-ARGS", result.stdout)

    def test_missing_llamafactory_launcher_is_rejected(self):
        (self.workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\npython train.py\n",
            encoding="utf-8",
        )
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-LAUNCHER-MISSING", result.stdout)

    def test_production_parser_rejects_unknown_yaml_key(self):
        self.write_config(unknown_posttrain_option=1)
        result = self.run_preflight(runtime=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-RUNTIME-PARSER", result.stdout)
        self.assertIn("unknown_posttrain_option", result.stdout)

    def test_production_parser_accepts_valid_yaml_and_callbacks(self):
        self.write_config(
            model_name_or_path="dummy-model",
            deepspeed="null",
            stage="sft",
            do_train="true",
            finetuning_type="lora",
            packing="true",
        )
        result = self.run_preflight(runtime=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PREFLIGHT PASS", result.stdout)

    def test_cpu_preflight_accepts_bf16_gpu_training_configuration(self):
        self.write_config(
            model_name_or_path="dummy-model", deepspeed="null",
            stage="sft", do_train="true", finetuning_type="lora",
            packing="true", bf16="true", use_cpu="false",
        )
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            result = self.run_preflight(runtime=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PREFLIGHT PASS", result.stdout)

    def test_cpu_preflight_still_rejects_conflicting_precision(self):
        self.write_config(
            model_name_or_path="dummy-model", deepspeed="null",
            stage="sft", do_train="true", finetuning_type="lora",
            bf16="true", fp16="true",
        )
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            result = self.run_preflight(runtime=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("At most one of fp16 and bf16", result.stdout)

    def test_production_parser_rejects_invalid_save_strategy(self):
        self.write_config(
            model_name_or_path="dummy-model",
            deepspeed="null",
            stage="sft",
            do_train="true",
            finetuning_type="lora",
            save_strategy="sometimes",
        )
        result = self.run_preflight(runtime=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-RUNTIME-PARSER", result.stdout)
        self.assertIn("not a valid SaveStrategy", result.stdout)

    def test_runtime_parser_resolves_configured_base_environment(self):
        base_env = self.run / "configured-base-env"
        python = base_env / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        source = base_env / "source/LLaMA-Factory/src"
        source.mkdir(parents=True)
        module = load_preflight_module()
        env = {
            "BASE_CONDA_ENV_PATH": str(base_env),
            "LLAMA_FACTORY_SRC_PATH": str(base_env / "source/LLaMA-Factory"),
        }
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(module.find_runtime_parser(self.run), (python, source))

    def test_production_parser_resolves_deepspeed_snapshot_paths(self):
        config = {"train_batch_size": "auto", "train_micro_batch_size_per_gpu": "auto",
                  "gradient_accumulation_steps": "auto", "zero_optimization": {"stage": 2}}
        (self.workspace / 'ds.json').write_text(json.dumps(config))
        # Nested YAML files still resolve relative paths from the workspace,
        # matching the real launcher's /frozen_code working directory.
        nested = self.workspace / 'configs/train.yaml'
        nested.parent.mkdir()
        module = load_preflight_module()
        for reference in ('/frozen_code/ds.json', '/run/workspace/ds.json', 'ds.json'):
            with self.subTest(reference=reference):
                self.write_config(model_name_or_path='dummy-model', deepspeed=reference,
                                  stage='sft', do_train='true', finetuning_type='full', packing='true')
                nested.write_bytes((self.workspace / 'train.yaml').read_bytes())
                original = nested.read_bytes()
                report = module.Report()
                module.validate_runtime_parser(nested, self.run, report, workspace=self.workspace)
                self.assertEqual(report.errors, [])
                self.assertEqual(nested.read_bytes(), original)

    def test_production_parser_still_rejects_malformed_deepspeed_snapshot(self):
        self.write_config(model_name_or_path='dummy-model', stage='sft', do_train='true',
                          finetuning_type='full', packing='true')
        (self.workspace / 'ds.json').write_text('{invalid json')
        result = self.run_preflight(runtime=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('LF-RUNTIME-PARSER', result.stdout)
        self.assertIn('JSONDecodeError', result.stdout)

    def test_production_preflight_accepts_inline_deepspeed_object(self):
        config = {
            "train_batch_size": "auto", "train_micro_batch_size_per_gpu": "auto",
            "gradient_accumulation_steps": "auto", "gradient_clipping": "auto",
            "bf16": {"enabled": "auto"},
            "zero_optimization": {
                "stage": 2, "allgather_partitions": True,
                "allgather_bucket_size": 500000000, "overlap_comm": False,
                "reduce_scatter": True, "reduce_bucket_size": 500000000,
                "contiguous_gradients": True, "round_robin_gradients": True,
            },
        }
        self.write_config(model_name_or_path='dummy-model', stage='sft', do_train='true',
                          finetuning_type='full', packing='true',
                          deepspeed=json.dumps(config, separators=(',', ':')))
        path = self.workspace / 'train.yaml'
        original = path.read_bytes()
        result = self.run_preflight(runtime=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PREFLIGHT PASS', result.stdout)
        self.assertEqual(path.read_bytes(), original)

    def test_overlong_deepspeed_path_reports_error_without_crashing(self):
        self.write_config(deepspeed='x' * 300)
        result = self.run_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('LF-DEEPSPEED-PATH', result.stdout)
        self.assertNotIn('Traceback', result.stderr)

    def test_runtime_parser_bounds_threads_without_changing_training_environment(self):
        module = load_preflight_module()
        report = module.Report()
        environment = {"OPENBLAS_NUM_THREADS": "64", "OMP_NUM_THREADS": "32"}
        result = subprocess.CompletedProcess([], 0, stdout='{}', stderr='')
        with mock.patch.dict(os.environ, environment, clear=True), \
             mock.patch.object(module, 'find_runtime_parser', return_value=(Path('/python'), Path('/source'))), \
             mock.patch.object(module.subprocess, 'run', return_value=result) as launch:
            module.validate_runtime_parser(self.workspace / 'train.yaml', self.run, report)
            checker_env = launch.call_args.kwargs['env']
            self.assertEqual(checker_env['OPENBLAS_NUM_THREADS'], '1')
            self.assertEqual(checker_env['OMP_NUM_THREADS'], '1')
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '64')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '32')
            self.assertEqual(report.errors, [])

    def test_runtime_parser_prefers_frozen_run_source(self):
        base_env = self.run / "configured-base-env"
        python = base_env / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        shared_source = base_env / "source/LLaMA-Factory/src"
        shared_source.mkdir(parents=True)
        frozen_source = self.run / "env_source/LLaMA-Factory/src"
        frozen_source.mkdir(parents=True)
        module = load_preflight_module()
        env = {
            "BASE_CONDA_ENV_PATH": str(base_env),
            "LLAMA_FACTORY_SRC_PATH": str(base_env / "source/LLaMA-Factory"),
        }
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                module.find_runtime_parser(self.run),
                (python, frozen_source),
            )


if __name__ == "__main__":
    unittest.main()
