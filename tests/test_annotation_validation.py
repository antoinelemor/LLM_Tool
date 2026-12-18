"""Offline coverage of strict JSON acceptance, bounded retries and saved rows."""
import concurrent.futures
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from llm_tool.annotators import llm_annotator as ll
from llm_tool.cli import annotation_workflow as wizard
from llm_tool.pipelines.pipeline_controller import PipelineController
from llm_tool.utils import annotation_validation as av


RULE = {
    "type": "object",
    "properties": {"label": {"enum": ["yes", "no"]}},
    "required": ["label"],
    "additionalProperties": False,
}
GOOD = '{"label": "yes"}'
BAD = '{"label": "maybe"}'


def prompt(prefix=""):
    return dict(prompt="Classify.", expected_keys=["label"], prefix=prefix, response_schema=RULE)


class ValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.model = ll.LLMAnnotator(settings=object())
        self.model.local_client = Mock()
        self.generate = self.model.local_client.generate
        self.source = self.folder / "source.csv"
        pd.DataFrame({"id": [1, 2, 3], "text": ["One", "Two", "Three"]}).to_csv(self.source, index=False)
        self.config = dict(
            provider="ollama", model="offline", text_column="text", text_columns=["text"],
            data_source="csv", file_path=str(self.source), output_path=str(self.folder / "output.csv"),
            identifier_column="id", prompts=[prompt()], num_processes=1,
            warmup=False, export_to_doccano=False, disable_tqdm=True,
            retry_delay=0, max_consecutive_errors=1, save_incrementally=True,
        )

    def run_model(self, config):
        with (
            patch.object(ll, "_get_process_annotator", return_value=self.model),
            patch.object(ll, "get_filter_logger", return_value=Mock()),
            patch.object(self.model, "_setup_model_client"),
            patch.object(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor),
        ):
            return self.model.annotate(config)

    def test_syntax_duplicates_nonobject_and_semantic_errors(self):
        for raw in [
            None, "", "  ", "null", "123", '["yes"]', "{}", '{"label": ',
            '{"label": "yes", "label": "no"}', '{"label": true}', '{"label": "yes"} trailing',
            '{"label": null}', BAD, '{"label":"yes","extra":1}', '{"label":NaN}',
            '{"label":-Infinity}', '{"label":1e400}', '{"label":"\\ud800"}',
            '«{"label":"yes"}»', '~~~json\n{"label":"yes"}\n~~~',
        ]:
            with self.subTest(raw=raw), self.assertRaises(av.InvalidAnnotation):
                av.validate_reply(raw, prompt())
            self.assertFalse(av.valid_saved(raw, [prompt()]))
        self.assertEqual(json.loads(av.validate_reply(GOOD, prompt())), {"label": "yes"})

    def test_generic_rule_respects_explicit_null_and_empty_values(self):
        generic = dict(expected_keys=["a", "b", "c"], response_schema=av.load_schema("", ["a", "b", "c"]))
        self.assertTrue(av.valid_saved('{"a":null,"b":[],"c":""}', [generic]))
        self.assertFalse(av.valid_saved('{"a":null,"b":[]}', [generic]))

    def test_cli_embeds_local_schema_and_legacy_default(self):
        path = self.folder / "rule.json"
        path.write_text(json.dumps(RULE), encoding="utf-8-sig")
        cfg = {"prompt": {"name": "example", "keys": ["label"]}, "prefix": ""}
        with patch.object(wizard.Confirm, "ask", return_value=False):
            wizard._ask_response_validation(Mock(), [cfg])
        self.assertEqual(wizard._schema_setting(cfg), {})
        with patch.object(wizard.Confirm, "ask", return_value=True), \
                patch.object(wizard.Prompt, "ask", return_value=str(path)):
            wizard._ask_response_validation(Mock(), [cfg])
        path.unlink()
        self.assertEqual(json.loads(json.dumps(wizard._schema_setting(cfg)))["response_schema"], RULE)
        with self.assertRaises(ValueError):
            av.validator({"properties": {"a": {"$ref": "https://example.invalid/schema"}}})
        with self.assertRaises(ValueError):
            av.validator({"type": "wrong"})

    def test_disabled_validation_keeps_the_original_generation_path(self):
        legacy = Mock()
        legacy.analyze_text_with_model.return_value = '{"a":null}'
        result = ll._generate_checked(legacy, {}, text="test")
        legacy.analyze_text_with_model.assert_called_once_with(text="test")
        self.assertEqual(result, '{"a":null}')

    def test_retry_then_accept_one_answer(self):
        self.generate.side_effect = ['{"label":', BAD, GOOD]
        with patch.object(ll, "clean_json_output", side_effect=AssertionError("lossy cleanup")):
            result = self.run_model(dict(self.config, annotation_sample_size=1))
        self.assertEqual(self.generate.call_count, 3)
        self.assertEqual(result["total_annotated"], 1)
        self.assertEqual(result["validation_pending"], 0)
        self.assertEqual(pd.read_csv(result["output_file"]).annotation.dropna().tolist(), [GOOD])

    def test_failures_are_blank_excluded_from_counts_and_do_not_reset_service(self):
        for workers in [1, 4]:
            with self.subTest(workers=workers):
                self.generate.reset_mock()
                self.generate.return_value = BAD
                out = self.folder / f"failed{workers}.csv"
                result = self.run_model(dict(self.config, num_processes=workers, output_path=str(out)))
                self.assertEqual(self.generate.call_count, 9)
                self.assertEqual(result["total_annotated"], 0)
                self.assertEqual(result["validation_pending"], 3)
                self.assertEqual(result["errors"], 3)
                frame = pd.read_csv(out)
                self.assertEqual(frame.id.tolist(), [1, 2, 3])
                self.assertTrue(frame.annotation.isna().all())
                self.assertEqual({call[0] for call in self.model.local_client.method_calls}, {"generate"})

    def test_partial_multi_prompt_merge_is_never_a_success(self):
        prompts = [prompt("first"), prompt("other")]
        self.generate.side_effect = [GOOD, BAD, BAD, BAD]
        result = self.run_model(dict(self.config, prompts=prompts, annotation_sample_size=1))
        self.assertEqual(self.generate.call_count, 4)
        self.assertEqual(result["total_annotated"], 0)
        self.assertEqual(result["validation_pending"], 1)
        self.assertTrue(pd.read_csv(result["output_file"]).annotation.isna().all())
        self.assertTrue(av.valid_saved('{"first_label":"yes","other_label":"no"}', prompts))
        self.assertFalse(av.valid_saved('{"first_label":"yes"}', prompts))
        with self.assertRaises(ValueError):
            av.check_prompts([prompt(), prompt()])

    def test_resume_keeps_valid_answers_and_only_submits_rejected_and_blank(self):
        saved = self.folder / "saved.csv"
        pd.read_csv(self.source).assign(annotation=[GOOD, BAD, None]).to_csv(saved, index=False)
        original = saved.read_bytes()
        self.generate.return_value = '{"label":"no"}'
        result = self.run_model(dict(self.config, resume=True, file_path=str(saved)))
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(result["total_annotated"], 3)
        self.assertEqual(result["validation_pending"], 0)
        values = pd.read_csv(result["output_file"]).annotation
        self.assertEqual(values.tolist(), [GOOD, '{"label": "no"}', '{"label": "no"}'])
        self.assertEqual(saved.read_bytes(), original)

    def test_resume_menu_uses_the_same_rules_for_saved_counts_and_skip_lists(self):
        saved = self.folder / "saved.csv"
        pd.read_csv(self.source).assign(annotation=[GOOD, BAD, None]).to_csv(saved, index=False)
        original = saved.read_bytes()
        metadata = {
            "annotation_session": {"status": "running", "session_id": "offline"},
            "data_source": dict(file_path=str(self.source), identifier_column="id",
                                data_format="csv", total_rows="all", text_column="text"),
            "model_configuration": dict(provider="ollama", model_name="offline"),
            "processing_configuration": {"parallel_workers": 4},
            "prompts": [prompt()], "output": {"output_path": str(saved)},
        }
        dirs = {"metadata": self.folder / "metadata", "annotated_data": self.folder / "annotated_data"}
        self.generate.return_value = GOOD
        plans = []

        def run(plan):
            plans.append(plan)
            settings = SimpleNamespace(paths=SimpleNamespace(data_dir=self.folder))
            config = PipelineController._prepare_annotation_config(SimpleNamespace(settings=settings), plan)
            config.update(disable_tqdm=True, export_to_doccano=False, warmup=False)
            return SimpleNamespace(errors=[], annotation_results=self.run_model(config))

        cli = Mock()
        with (
            patch.object(wizard, "_preflight_ollama_endpoint", return_value=True),
            patch.object(wizard, "_resume_ollama_endpoint_settings", return_value={}),
            patch.object(wizard.Confirm, "ask", side_effect=lambda question, **kw: kw["default"]),
            patch.object(PipelineController, "__init__", return_value=None),
            patch("llm_tool.utils.rich_progress_manager.RichProgressManager"),
            patch("llm_tool.pipelines.enhanced_pipeline_wrapper.EnhancedPipelineWrapper") as wrapper,
        ):
            wrapper.return_value.run_pipeline.side_effect = run
            ok = wizard.execute_from_metadata(cli, metadata, "resume", self.folder / "parent.json", dirs)
            self.assertTrue(ok, str(cli.console.print.call_args_list[-3:]))
        plan, = plans
        self.assertEqual(plan["annotation_sample_size"], 2)
        # CSV resume has already restored the valid row in source order.
        # No extra skip filter should exclude other rows with shared IDs.
        self.assertNotIn("skip_annotation_pairs", plan)
        self.assertNotIn("skip_annotation_ids", plan)
        self.assertEqual(
            {call.kwargs["prompt"].splitlines()[-1] for call in self.generate.call_args_list},
            {"Two", "Three"},
        )
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(saved.read_bytes(), original)
        state = json.loads((dirs["metadata"] / "session_state.json").read_bytes())
        self.assertEqual(state["annotation_progress"]["completed"], 3)
        self.assertEqual(state["prompts"][0]["response_schema"], RULE)
        self.assertEqual(pd.read_csv(state["output"]["output_path"]).annotation.tolist(), [GOOD] * 3)

    def test_batch_validates_before_cleanup_and_never_publishes_padded_failures(self):
        api = Mock()
        job = SimpleNamespace(id="dummy", status="completed", output_file_id="result",
                              request_counts={"total": 3, "completed": 3, "failed": 0})
        api.batches.create.return_value = api.batches.retrieve.return_value = job

        def fake_upload(file, purpose):
            rows = []
            for line, reply in zip(file, [GOOD, BAD, '{"label":"yes","label":"no"}']):
                item = json.loads(line)
                body = {"choices": [{"message": {"content": reply}}]}
                rows.append(json.dumps({"custom_id": item["custom_id"], "response": {"body": body}}))
            api.files.content.return_value = SimpleNamespace(content=("\n".join(rows) + "\n").encode())
            return SimpleNamespace(id="input")

        api.files.create.side_effect = fake_upload
        fallback = Mock()
        fallback.generate.side_effect = [GOOD, BAD, BAD]
        self.model.api_client = fallback
        config = dict(self.config, provider="openai", annotation_mode="openai_batch",
                      api_key="offline", openai_batch_dir=str(self.folder / "batch"))
        with (
            patch.object(ll, "HAS_OPENAI", True),
            patch.object(ll, "OpenAI", return_value=api, create=True),
            patch.object(ll, "clean_json_output", side_effect=AssertionError("lossy cleanup")),
        ):
            result = self.run_model(config)
        self.assertEqual(fallback.generate.call_count, 3)
        self.assertEqual(result["validation_pending"], 1)
        self.assertEqual(result["total_annotated"], 2)
        self.assertEqual(pd.read_csv(result["output_file"]).annotation.isna().tolist(), [False, False, True])
