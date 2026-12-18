"""Interactions between sparse resume, document context and validation."""
import concurrent.futures
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from llm_tool.annotators import llm_annotator as ll
from llm_tool.cli import annotation_workflow as cli
from llm_tool.pipelines.pipeline_controller import PipelineController


class CombinedAnnotationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "sentences.csv"
        self.checkpoint = self.folder / "partial.csv"
        # Same text, different IDs. Interleaved documents. Non-lexical order.
        self.frame = pd.DataFrame({
            "id": ["001", "1", "001", "1", "001", "z"],
            "sentence.id": [2, 1, 10, 2, 1, 1],
            "text": ["target", "target", "after", "other", "before", "singleton"],
        })
        self.frame.to_csv(self.source, index=False)
        self.key = "id+sentence.id"
        self.answer = '{"label":"yes"}'
        self.bad = '{"label":"outside"}'
        self.window = dict(enabled=True, sentences_before=3, sentences_after=3,
                           document_id_column="id", sentence_order_column="sentence.id")
        self.prompt = dict(
            prompt_content="Label.", expected_keys=["label"], prefix="",
            response_schema={"type": "object", "properties": {"label": {"enum": ["yes", "no"]}}},
        )
        saved = self.frame.iloc[[4, 2, 1, 0, 4, 3]].copy()
        saved[self.key] = saved.id + "|" + saved["sentence.id"].astype(str)
        saved["annotation"] = [self.answer, self.answer, self.answer, self.bad, '{"label":', ""]
        saved["annotation_inference_time"] = [0.5, 0.6, 0.7, 6.0, 7.0, 8.0]
        saved.to_csv(self.checkpoint, index=False)
        self.state = {
            "annotation_session": {"status": "running"},
            "data_source": dict(file_path=str(self.source), text_column="text", data_format="csv",
                                identifier_column=self.key, requested_rows=6, total_rows="all"),
            "processing_configuration": dict(context_window_config=self.window, parallel_workers=4),
            "annotation_progress": dict(requested=6, completed=0, remaining=6),
            "model_configuration": dict(provider="ollama", model_name="mock"),
            "prompts": [self.prompt],
            "output": dict(output_path=str(self.checkpoint)),
        }
        self.parent = self.folder / "parent.json"
        self.parent.write_text(json.dumps(self.state), encoding="utf8")
        self.originals = {p: p.read_bytes() for p in (self.source, self.checkpoint, self.parent)}

    def restore(self):
        return ll.LLMAnnotator(settings=object()).restore_csv_checkpoint(
            self.source, self.checkpoint, self.key, "text", prompts=[self.prompt],
            context_config=self.window,
        )

    def test_invalid_duplicate_cannot_displace_a_valid_answer(self):
        restored = self.restore()
        self.assertEqual(restored[self.key].tolist(), ["001|2", "1|1", "001|10", "1|2", "001|1", "z|1"])
        self.assertEqual(restored.index[restored.annotation.isna()].tolist(), [0, 3, 5])
        self.assertEqual(restored.annotation_inference_time.dropna().tolist(), [0.7, 0.6, 0.5])
        self.assertTrue(restored.loc[[0, 3, 5], "annotation_inference_time"].isna().all())

    def test_conflicting_valid_answers_still_require_review(self):
        old = pd.read_csv(self.checkpoint, dtype={"id": str})
        old.at[4, "annotation"] = '{"label":"no"}'
        old.to_csv(self.checkpoint, index=False)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.restore()

    def run_session(self, parent, name, workers, leave_one):
        meta = json.loads(parent.read_bytes())
        meta["processing_configuration"]["parallel_workers"] = workers
        meta["annotation_session"]["session_id"] = meta["session_id"] = name
        dirs = {key: self.folder / name / key for key in ("metadata", "annotated_data")}
        received = []
        expected_text = ll._format_context_prompt("before", "target", "after", ll.DEFAULT_CONTEXT_LABELS)

        def reply(**kwargs):
            text = kwargs["text"]
            received.append(text)
            if text == expected_text and leave_one:
                return self.bad
            return '{"label":"no"}'

        def simulate(plan):
            settings = SimpleNamespace(paths=SimpleNamespace(data_dir=self.folder))
            config = PipelineController._prepare_annotation_config(SimpleNamespace(settings=settings), plan)
            config.update(warmup=False, disable_tqdm=True, export_to_doccano=False)
            model = ll.LLMAnnotator(settings=object())
            fake = SimpleNamespace(analyze_text_with_model=reply)
            with (
                patch.object(model, "_setup_model_client"),
                patch.object(ll, "get_filter_logger", return_value=Mock()),
                patch.object(ll, "_get_process_annotator", return_value=fake),
                patch.object(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor),
            ):
                result = model.annotate(config)
            return SimpleNamespace(errors=[], annotation_results=result)

        shell = Mock()
        with (
            patch.object(cli, "_preflight_ollama_endpoint", return_value=True),
            patch.object(cli, "_resume_ollama_endpoint_settings", return_value={}),
            patch.object(cli.Confirm, "ask", side_effect=lambda q, **kw: kw["default"]),
            patch.object(PipelineController, "__init__", return_value=None),
            patch("llm_tool.utils.rich_progress_manager.RichProgressManager"),
            patch("llm_tool.pipelines.enhanced_pipeline_wrapper.EnhancedPipelineWrapper") as wrapper,
        ):
            wrapper.return_value.run_pipeline.side_effect = simulate
            if leave_one:
                with self.assertRaisesRegex(cli.AnnotationCancelled, "1 row"):
                    cli.execute_from_metadata(shell, meta, "resume", parent, dirs)
            else:
                self.assertTrue(cli.execute_from_metadata(shell, meta, "resume", parent, dirs))
        path = dirs["metadata"] / "session_state.json"
        state = json.loads(path.read_bytes())
        output = Path(state["output"]["output_path"])
        self.assertTrue(output.is_relative_to(dirs["annotated_data"]))
        self.assertEqual(state["prompts"], [self.prompt])
        self.assertEqual(state["processing_configuration"]["context_window_config"], self.window)
        self.assertEqual(Path(state["data_source"]["file_path"]), self.source)
        progress = state["annotation_progress"]
        pending = int(leave_one)
        self.assertEqual(progress["completed"], 6 - pending)
        self.assertEqual(progress["remaining"], pending)
        self.assertEqual(progress["last_completed"], progress["completed"])
        self.assertNotIn("remaining_after_resume", progress)
        self.assertEqual(state["annotation_session"]["status"], "running" if leave_one else "completed")
        self.assertEqual(received.count(expected_text), 3 if leave_one else 1)
        self.assertEqual(len(received), 5 if leave_one else 1)
        if leave_one:
            self.assertIn(ll._format_context_prompt("target", "other", "", ll.DEFAULT_CONTEXT_LABELS), received)
            self.assertIn(ll._format_context_prompt("", "singleton", "", ll.DEFAULT_CONTEXT_LABELS), received)
        data = pd.read_csv(output, dtype={"id": str})
        pd.testing.assert_frame_equal(data[self.frame.columns], self.frame)
        self.assertEqual(data.annotation.isna().sum(), pending)
        self.assertEqual(data.loc[[1, 2, 4], "annotation"].tolist(), [self.answer] * 3)
        self.assertEqual(data.loc[[1, 2, 4], "annotation_inference_time"].tolist(), [0.7, 0.6, 0.5])
        for p, original in self.originals.items():
            self.assertEqual(p.read_bytes(), original)
        self.originals.update({p: p.read_bytes() for p in (path, output)})
        return path

    def test_parallel_failure_then_serial_resume(self):
        first = self.run_session(self.parent, "parallel", 4, True)
        self.run_session(first, "serial", 1, False)

    def test_serial_failure_then_parallel_resume(self):
        first = self.run_session(self.parent, "serial", 1, True)
        self.run_session(first, "parallel", 4, False)
