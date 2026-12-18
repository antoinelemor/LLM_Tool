"""Offline regression tests for Resume with incremental CSV output."""
import concurrent.futures
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from llm_tool.annotators import llm_annotator as ll
from llm_tool.cli import annotation_workflow as workflow
from llm_tool.pipelines.pipeline_controller import PipelineController


class TestCsvResume(unittest.TestCase):
    identifier = "group+number"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "source.csv"
        self.checkpoint = self.folder / "partial.csv"
        self.ann = ll.LLMAnnotator(settings=object())
        self.data = pd.DataFrame({
            "group": ["a"] * 6,
            "number": range(1, 7),
            "text": [f"row {i}" for i in range(1, 7)],
        })
        self.data.to_csv(self.source, index=False)
        self.saved = self.data.iloc[[0, 2, 1]].copy()
        self.saved[self.identifier] = ["a|1", "a|3", "a|2"]
        self.saved["annotation"] = ['{"label":1}', '{"label":3}', " "]
        self.saved["annotation_inference_time"] = [0.25, 0.75, 0.0]
        self.saved.to_csv(self.checkpoint, index=False)

    def restore(self, frame, identifier=None):
        frame.to_csv(self.checkpoint, index=False)
        return self.ann.restore_csv_checkpoint(
            self.source, self.checkpoint, identifier or self.identifier, "text"
        )

    def test_only_completed_rows_in_sparse_file(self):
        data = self.restore(self.saved.iloc[:2])
        self.assertEqual(data.number.tolist(), list(range(1, 7)))
        self.assertEqual(data.index[data.annotation.isna()].tolist(), [1, 3, 4, 5])
        self.assertEqual(data.annotation_inference_time.dropna().tolist(), [0.25, 0.75])

    def test_empty_and_full_checkpoints(self):
        data = self.restore(self.saved.iloc[:0])
        self.assertTrue(data.annotation.isna().all())
        data["annotation"] = '{"ok":true}'
        self.assertEqual(self.restore(data).annotation.count(), 6)

    def test_generated_ids_follow_source_not_worker_order(self):
        saved = self.saved.assign(llm_annotation_id=[1, 3, 2])
        data = self.restore(saved, "llm_annotation_id")
        self.assertEqual(data.llm_annotation_id.tolist(), list(range(1, 7)))
        self.assertEqual(data.annotation.dropna().index.tolist(), [0, 2])

    def test_same_identifier_distinct_text(self):
        data = self.restore(self.saved, "group")
        self.assertEqual(data.annotation.dropna().index.tolist(), [0, 2])

    def test_duplicate_attempts(self):
        for retry in [self.saved.iloc[:1], self.saved.iloc[:1].assign(annotation="")]:
            data = self.restore(pd.concat([self.saved, retry]))
            self.assertEqual(data.annotation.count(), 2)
        conflict = self.saved.iloc[:1].assign(annotation='{"label":2}')
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.restore(pd.concat([self.saved, conflict]))

    def test_mismatches_fail_closed(self):
        for field, value in [("text", "edited"), (self.identifier, "unknown")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.restore(self.saved.assign(**{field: value}))
        with self.assertRaises(ValueError):
            self.restore(self.saved.drop(columns=[self.identifier]))
        pd.concat([self.data, self.data.iloc[:1]]).to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.restore(self.saved)

    def test_failed_write_does_not_replace_last_good_save(self):
        before = self.checkpoint.read_bytes()
        with patch.object(self.ann, "_save_data", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.ann._save_checkpoint(self.data, self.checkpoint, "csv", True)
        self.assertEqual(self.checkpoint.read_bytes(), before)
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.checkpoint})

    def metadata(self):
        return {
            "annotation_session": {"status": "running", "session_id": "parent"},
            "data_source": {
                "file_path": str(self.source), "data_format": "csv",
                "identifier_column": self.identifier, "text_column": "text",
                "total_rows": "all", "requested_rows": 6,
            },
            "annotation_progress": {"requested": 6, "completed": 0, "remaining": 6},
            "processing_configuration": {
                "parallel_workers": 4,
                "context_window_config": {
                    "enabled": True, "sentences_before": 3, "sentences_after": 3,
                },
            },
            "prompts": [{"prompt_content": "Label", "expected_keys": ["label"]}],
            "model_configuration": {"provider": "ollama", "model_name": "offline"},
            "output": {"output_path": str(self.checkpoint), "output_format": "csv"},
        }

    def resume(self, parent, child, worker):
        state = json.loads(parent.read_bytes())
        state["session_id"] = state["annotation_session"]["session_id"] = child
        dirs = {key: self.folder / child / key for key in ("metadata", "annotated_data")}
        cli = Mock()
        cli.settings.paths.data_dir = self.folder
        with (
            patch.object(workflow, "_resume_ollama_endpoint_settings", return_value={}),
            patch.object(workflow, "_preflight_ollama_endpoint", return_value=True),
            patch.object(workflow.Confirm, "ask", side_effect=lambda q, **kw: kw["default"]),
            patch.object(PipelineController, "__init__", return_value=None),
            patch("llm_tool.utils.rich_progress_manager.RichProgressManager"),
            patch("llm_tool.pipelines.enhanced_pipeline_wrapper.EnhancedPipelineWrapper") as wrap,
        ):
            wrap.return_value.run_pipeline.side_effect = worker
            ok = workflow.execute_from_metadata(cli, state, "resume", parent, dirs)
            self.assertTrue(ok, str(cli.console.print.call_args_list[-2:]))
        return dirs["metadata"] / "session_state.json"

    def test_missing_checkpoint_cannot_start_a_fresh_run(self):
        parent = self.folder / "parent.json"
        parent.write_text(json.dumps(self.metadata()), encoding="utf8")
        self.checkpoint.unlink()
        worker = Mock()
        with self.assertRaises(workflow.AnnotationCancelled):
            self.resume(parent, "child", worker)
        worker.assert_not_called()

    def test_interrupt_resume_and_complete(self):
        parent = self.folder / "parent.json"
        parent.write_text(json.dumps(self.metadata()), encoding="utf8")
        originals = {p: p.read_bytes() for p in (self.source, self.checkpoint, parent)}
        calls = []

        class Interrupted(BaseException):
            pass

        def run(plan):
            settings = SimpleNamespace(paths=SimpleNamespace(data_dir=self.folder))
            cfg = PipelineController._prepare_annotation_config(SimpleNamespace(settings=settings), plan)
            cfg["disable_tqdm"] = True
            frame, _ = self.ann._load_data(cfg)
            output = Path(plan["output_path"])
            self.assertNotIn(output, originals)

            def answer(task):
                return {
                    "identifier": task["identifier"], "inference_time": 1.0,
                    "final_json": json.dumps({"label": task["index"] + 1}), "status": "success",
                }

            real_execute = self.ann._execute_parallel_annotation

            def inspect(data, tasks, *args):
                calls.append([t["index"] + 1 for t in tasks])
                self.assertEqual(len(tasks), plan["annotation_sample_size"])
                if len(calls) == 1:
                    self.assertEqual(tasks[0]["context_before"], "row 1")
                    self.assertEqual(tasks[0]["context_after"], "row 3\nrow 4\nrow 5")
                    real_execute(data, tasks[:1], *args)
                    raise Interrupted()
                return real_execute(data, tasks, *args)

            with (
                patch.object(ll, "get_filter_logger", return_value=Mock()),
                patch.object(ll, "process_single_prompt", side_effect=answer),
                patch.object(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor),
                patch.object(self.ann, "_execute_parallel_annotation", side_effect=inspect),
            ):
                self.ann._annotate_data(frame, cfg["prompts"], cfg)
            return SimpleNamespace(errors=[], annotation_results={"output_file": str(output)})

        with self.assertRaises(Interrupted):
            self.resume(parent, "first", run)
        first = self.folder / "first" / "metadata" / "session_state.json"
        child = json.loads(first.read_bytes())
        self.assertEqual(Path(child["data_source"]["file_path"]), self.source)
        copy = Path(child["output"]["output_path"])
        self.assertEqual(pd.read_csv(copy).annotation.count(), 3)
        originals.update({first: first.read_bytes(), copy: copy.read_bytes()})
        final = self.resume(first, "second", run)
        self.assertEqual(calls, [[2, 4, 5, 6], [4, 5, 6]])
        state = json.loads(final.read_bytes())
        self.assertEqual(state["annotation_progress"]["completed"], 6)
        result = pd.read_csv(state["output"]["output_path"])
        self.assertEqual(result.number.tolist(), list(range(1, 7)))
        self.assertEqual([json.loads(x)["label"] for x in result.annotation], list(range(1, 7)))
        self.assertEqual(result.annotation_inference_time.tolist(), [0.25, 1, 0.75, 1, 1, 1])
        for path, data in originals.items():
            self.assertEqual(path.read_bytes(), data)
