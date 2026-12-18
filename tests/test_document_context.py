"""Synthetic, offline tests for per-document sentence context."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from llm_tool.annotators import llm_annotator as ll
from llm_tool.cli import annotation_workflow as wizard


class DocumentContextTest(unittest.TestCase):
    def setUp(self):
        self.annotator = ll.LLMAnnotator(settings=object())
        # Nonconsecutive indices, interleaved documents and string order numbers.
        self.source = pd.DataFrame(
            {
                "id": ["A", "B", "A", "C", "B", "A"],
                "sentence.id": ["2", "2", "10", "1", "1", "1"],
                "text": ["A2", "B2", "A10", "C1", "B1", "A1"],
            },
            index=[41, 8, 24, 92, 11, 3],
        )
        self.window = dict(
            enabled=True, sentences_before=3, sentences_after=3,
            document_id_column="id", sentence_order_column="sentence.id",
        )
        self.config = dict(
            model="dummy", text_columns=["text"], identifier_column="id+sentence.id",
            context_window_config=self.window, warmup=False,
        )
        self.prompts = [{"prompt": "Label the target."}]

    def context(self, idx, **overrides):
        return ll._build_context_text(self.source, idx, "text", dict(self.window, **overrides))

    def collect(self, workers=4, **settings):
        config = dict(self.config, num_processes=workers, **settings)
        method = "_execute_parallel_annotation" if workers > 1 else "_execute_sequential_annotation"
        with (
            patch.object(ll, "get_filter_logger", return_value=Mock()),
            patch.object(self.annotator, method, return_value=self.source) as execute,
        ):
            self.annotator._annotate_data(self.source, self.prompts, config)
        return execute.call_args.args[1]

    def test_group_by_id_order_numerically_keep_source_order(self):
        before = self.source.copy()
        self.assertEqual(self.context(3), ("", "A1", "A2\nA10"))
        self.assertEqual(self.context(41), ("A1", "A2", "A10"))
        self.assertEqual(self.context(24), ("A1\nA2", "A10", ""))
        self.assertEqual(self.context(8), ("B1", "B2", ""))
        self.assertEqual(self.context(92), ("", "C1", ""))
        self.assertEqual(self.context(24, sentences_before=1), ("A2", "A10", ""))
        self.assertEqual(self.context(41, sentences_after=0), ("A1", "A2", ""))
        pd.testing.assert_frame_equal(self.source, before)

    def test_sequential_and_parallel_task_identity_and_context(self):
        for workers in [1, 4]:
            with self.subTest(workers=workers), patch.object(
                ll, "_index_document_rows", wraps=ll._index_document_rows
            ) as index:
                tasks = self.collect(workers)
                index.assert_called_once()
                self.assertEqual([t["index"] for t in tasks], [41, 8, 24, 92, 11, 3])
                self.assertEqual([t["identifier"] for t in tasks],
                                 ["A|2", "B|2", "A|10", "C|1", "B|1", "A|1"])
                self.assertEqual(tasks[0]["context_before"], "A1")
                self.assertEqual(tasks[0]["context_after"], "A10")
                self.assertEqual(tasks[3]["context_before"] + tasks[3]["context_after"], "")
                self.assertNotIn("document_index", tasks[0])
                self.assertEqual(json.loads(json.dumps(tasks[0]["context_window_config"])), self.window)

    def test_sample_and_completed_rows_supply_neighbors(self):
        for strategy in ["head", "random"]:
            tasks = self.collect(annotation_sample_size=1, annotation_sampling_strategy=strategy)
            self.assertEqual(len(tasks), 1)
            task, = tasks
            before, _, after = self.context(task["index"])
            self.assertEqual((task["context_before"], task["context_after"]), (before, after))
        self.source["annotation"] = [None, "ok", "ok", "ok", "ok", "ok"]
        task, = self.collect(resume=True)
        self.assertEqual((task["context_before"], task["context_after"]), ("A1", "A10"))

    def test_csv_round_trip_preserves_distinct_document_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "in.csv", Path(folder) / "out.csv"
            source.write_text("id,sentence.id,text\n001,1,First\n1,1,Other\n001,2,Last\n", encoding="utf8")
            original = source.read_bytes()
            config = dict(
                self.config, data_source="csv", file_path=str(source), output_path=str(output),
                num_processes=1, disable_tqdm=True, save_incrementally=False,
                export_to_doccano=False, prompts=self.prompts, retry_delay=0,
            )
            fake = Mock()
            fake.analyze_text_with_model.return_value = '{"label":1}'
            with (
                patch.object(ll, "get_filter_logger", return_value=Mock()),
                patch.object(self.annotator, "_setup_model_client"),
                patch.object(ll, "_get_process_annotator", return_value=fake),
            ):
                self.annotator.annotate(config)
            self.assertEqual(source.read_bytes(), original)
            result = pd.read_csv(output, dtype={"id": str})
            self.assertEqual(result["id+sentence.id"].tolist(), ["001|1", "1|1", "001|2"])
            self.assertEqual(result.annotation.tolist(), ['{"label":1}'] * 3)
            calls = fake.analyze_text_with_model.call_args_list
            self.assertEqual(len(calls), 3)
            for call, parts in zip(calls, [("", "First", "Last"), ("", "Other", ""), ("First", "Last", "")]):
                self.assertEqual(
                    call.kwargs["text"], ll._format_context_prompt(*parts, ll.DEFAULT_CONTEXT_LABELS)
                )

    def test_prompt_payloads(self):
        task, = self.collect(annotation_sample_size=1)
        fake = Mock()
        fake.analyze_text_with_model.return_value = '{"label":1}'
        with patch.object(ll, "_get_process_annotator", return_value=fake):
            ll.process_single_prompt(task)
            ll.process_multiple_prompts(dict(task, prompts=self.prompts * 2))
        expected = ll._format_context_prompt("A1", "A2", "A10", ll.DEFAULT_CONTEXT_LABELS)
        self.assertEqual(fake.analyze_text_with_model.call_count, 3)
        for call in fake.analyze_text_with_model.call_args_list:
            self.assertEqual(call.kwargs["text"], expected)
            self.assertTrue(call.kwargs["context_formatted"])

    def test_batch_builds_same_prompt_without_submitting(self):
        class StopBeforeUpload(Exception):
            pass

        with tempfile.TemporaryDirectory() as folder:
            config = dict(self.config, api_key="offline", openai_batch_dir=folder)
            with (
                patch.object(ll, "HAS_OPENAI", True),
                patch.object(ll, "OpenAI", side_effect=StopBeforeUpload, create=True),
                self.assertRaises(StopBeforeUpload),
            ):
                with self.assertRaisesRegex(ValueError, "unique row identifier"):
                    self.annotator._execute_openai_batch_annotation(
                        self.source, self.source, self.prompts, ["text"], "sentence.id", config
                    )
                self.annotator._execute_openai_batch_annotation(
                    self.source, self.source.iloc[:1], self.prompts, ["text"], "id", config
                )
            path, = (Path(folder) / "chunks").glob("*.jsonl")
            body = json.loads(path.read_text(encoding="utf8"))["body"]
            expected = ll._format_context_prompt("A1", "A2", "A10", ll.DEFAULT_CONTEXT_LABELS)
            self.assertEqual(body["messages"][0]["content"], "Label the target.\n\n" + expected)

    def test_invalid_order_or_document_fails_before_dispatch(self):
        for column, value in [
            ("id", None), ("id", " "), ("sentence.id", "01"), ("sentence.id", None),
            ("sentence.id", "junk"), ("sentence.id", "1.5"), ("sentence.id", "inf"),
        ]:
            with self.subTest(column=column, value=value):
                data = self.source.copy()
                data.at[41, column] = value
                with self.assertRaises(ValueError):
                    ll._build_context_text(data, 41, "text", self.window)
        for column in ("missing", "id", None):
            with self.assertRaises(ValueError):
                self.context(41, sentence_order_column=column)
        with self.assertRaises(ValueError):
            self.context(999)
        with self.assertRaises(ValueError):
            ll._build_context_text(pd.concat([self.source, self.source]), 41, "text", self.window)

    def test_legacy_and_disabled_windows(self):
        old = dict(enabled=True, sentences_before=1, sentences_after=1)
        task = self.collect(context_window_config=old)[1]
        self.assertEqual((task["context_before"], task["context_after"]), ("A2", "A10"))
        task = self.collect(context_window_config={"enabled": False})[0]
        self.assertNotIn("context_before", task)
        self.assertNotIn("context_after", task)

    def test_wizard_offers_distinct_source_columns_and_persists_choice(self):
        columns = list(self.source.columns)
        with (
            patch.object(wizard.Confirm, "ask", side_effect=[True, True]),
            patch.object(wizard.IntPrompt, "ask", side_effect=[3, 3]),
            patch.object(wizard.Prompt, "ask", side_effect=["id", "sentence.id"]) as ask,
        ):
            settings = wizard._ask_context_window_config(Mock(), self.prompts, columns)
        self.assertNotIn("id", ask.call_args.kwargs["choices"])
        saved = json.loads(json.dumps(settings))
        for key, value in self.window.items():
            self.assertEqual(saved[key], value)
        with (
            patch.object(wizard.Confirm, "ask", side_effect=[True, False]),
            patch.object(wizard.IntPrompt, "ask", side_effect=[3, 3]),
            patch.object(wizard.Prompt, "ask") as ask,
        ):
            old = wizard._ask_context_window_config(Mock(), self.prompts, columns)
            ask.assert_not_called()
        self.assertNotIn("document_id_column", old)

    def test_partial_csv_without_identifier_cannot_supply_document_context(self):
        with tempfile.TemporaryDirectory() as path:
            tmp = Path(path)
            source, saved = tmp / "source.csv", tmp / "saved.csv"
            self.source.to_csv(source, index=False)
            self.source.iloc[:2].assign(annotation="ok").to_csv(saved, index=False)
            original = saved.read_bytes()
            state = {
                "annotation_session": {"status": "running"},
                "data_source": {"file_path": str(source), "data_format": "csv", "text_column": "text"},
                "processing_configuration": {"context_window_config": self.window},
                "output": {"output_path": str(saved)},
            }
            dirs = {"metadata": tmp / "metadata", "annotated_data": tmp / "output"}
            with patch.object(wizard, "_preflight_ollama_endpoint") as preflight:
                with self.assertRaisesRegex(wizard.AnnotationCancelled, "saved identifier"):
                    wizard.execute_from_metadata(Mock(), state, "resume", tmp / "parent.json", dirs)
                preflight.assert_not_called()
            self.assertEqual(saved.read_bytes(), original)
