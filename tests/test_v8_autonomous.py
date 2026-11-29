from __future__ import annotations

import json
from pathlib import Path
from random import Random
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import run_agent
from harness.report import _export_submission_zip, run_autonomous_pipeline
from harness.strategies.generator_synthesis import (
    SynthesisIteration,
    SynthesisResult,
    _parse_generator_reply,
    run_generator_synthesis,
)
from harness.strategies.rag_bank import RagBank
from harness.strategies.signals import analyze_variant
from harness.strategies.token_budget import TokenBudget
from harness.task_profile import load_declarative_profile


def _task(root: Path, *, correct_variants: bool = False) -> Path:
    task = root / "P"
    task.mkdir()
    (task / "statement.md").write_text("**Input**\n```\n2\n```\n**Output**\n```\n2\n```\n", encoding="utf-8")
    (task / "profile.json").write_text(json.dumps({
        "input": {"kind": "integer_tokens", "count": 1, "min": 1, "max": 5},
        "output": {"kind": "exact"},
    }), encoding="utf-8")
    for version in ("correct", "1", "2"):
        code = "print(int(input()))\n" if version == "correct" or correct_variants else "print(0)\n"
        (task / f"P-{version}.py").write_text(code, encoding="utf-8")
    return task


class SubmissionZipTest(unittest.TestCase):
    def test_incremental_checkpoints_publish_only_confirmed_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task(root)
            snapshots = []

            def inspect(*args, **kwargs):
                metadata = _export_submission_zip(*args, **kwargs)
                with ZipFile(metadata["path"]) as archive:
                    snapshots.append({name: archive.read(name) for name in archive.namelist()})
                return metadata

            with patch("harness.report._export_submission_zip", side_effect=inspect):
                report = run_autonomous_pipeline(task, root / "work", mode="zero-llm", seconds=8)
            self.assertEqual(snapshots, [{}, {"P-1.in": b"2\n"}, {"P-1.in": b"2\n", "P-2.in": b"2\n"}])
            metadata = report["summary"]["submission_zip"]
            self.assertEqual(Path(metadata["path"]), root / "work" / "submission_latest.zip")
            self.assertEqual(metadata["versions"], ["P-1", "P-2"])
            self.assertEqual(metadata["bytes"], Path(metadata["path"]).stat().st_size)

    def test_size_cap_omits_oversize_member_and_failed_replace_preserves_previous_zip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            large, small = root / "large", root / "small"
            large.write_bytes(Random(27).randbytes(15 * 1024 * 1024))
            small.write_bytes(b"2\n")
            ctx = SimpleNamespace(outcomes={
                vid: SimpleNamespace(version_id=vid, input_path=str(path), status="hacked")
                for vid, path in (("P-1", large), ("P-2", small))
            })
            path = root / "output.zip"
            report = _export_submission_zip({"P": ctx}, path)
            self.assertLessEqual(path.stat().st_size, 15 * 1024 * 1024)
            self.assertEqual(report["omitted_versions"], ["P-1"])
            with ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), ["P-2.in"])
            previous = path.read_bytes()
            with patch("harness.report.os.replace", side_effect=OSError("publication failed")):
                with self.assertRaises(OSError):
                    _export_submission_zip({}, path)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(root.glob(".output.zip.*.tmp")), [])

    def test_interruption_publishes_last_confirmed_candidate(self):
        from harness.confirmation import confirm_with_runner

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task(root)
            zip_path = root / "export" / "out.zip"

            def run(runner, profile, data, version, verdict, **kwargs):
                if version == "P-2":
                    raise KeyboardInterrupt(signal.SIGTERM)
                return confirm_with_runner(runner, profile, data, version, verdict, **kwargs)

            with patch("harness.report.confirm_with_runner", side_effect=run):
                report = run_autonomous_pipeline(task, root / "work", mode="zero-llm", seconds=8, export_zip=zip_path)
            self.assertEqual(report["metadata"]["interrupted_by"], signal.SIGTERM)
            self.assertEqual(report["summary"]["hacked_total"], 1)
            with ZipFile(zip_path) as archive:
                self.assertEqual(archive.namelist(), ["P-1.in"])


class ModelRoundTest(unittest.TestCase):
    def test_cli_forwards_zip_and_rag_options(self):
        with patch("run_agent.run_autonomous_pipeline", return_value={"summary": {"hacked_total": 1}}) as run, patch("builtins.print"):
            self.assertEqual(run_agent.main(["tasks", "--export-zip", "out.zip", "--rag-index", "rag.json"]), 0)
        self.assertEqual(run.call_args.kwargs["export_zip"], Path("out.zip"))
        self.assertEqual(run.call_args.kwargs["rag_index"], Path("rag.json"))

    def test_cli_maps_sigterm_to_exit_status_and_restores_handler(self):
        handler = signal.getsignal(signal.SIGTERM)

        def interrupted(*_args, **_kwargs):
            signal.raise_signal(signal.SIGTERM)

        with patch("run_agent.run_autonomous_pipeline", side_effect=interrupted):
            self.assertEqual(run_agent.main(["tasks"]), 128 + signal.SIGTERM)
        self.assertIs(signal.getsignal(signal.SIGTERM), handler)

    def test_refinement_reuses_history_and_seen_inputs_until_budget_exhaustion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = _task(root, correct_variants=True)
            rag_index = root / "rag.json"
            RagBank(1, "test", [], [], []).save(rag_index)
            visits = []

            def synthesize(problem, version, *_args, **kwargs):
                history = kwargs["previous_iterations"]
                seen = kwargs["seen_inputs"]
                budget = kwargs["budget"]
                self.assertEqual(kwargs["rag_index_path"], rag_index)
                reservation = budget.reserve(10, 10)
                if reservation is None:
                    return SynthesisResult(problem, version, iterations=[
                        SynthesisIteration(len(history) + 1, "", "", 0, 0, error="token budget exhausted"),
                    ])
                budget.reconcile(reservation, None)
                visits.append((version, len(history), id(seen)))
                seen.add(version)
                return SynthesisResult(problem, version, iterations=[
                    SynthesisIteration(len(history) + 1, "", "", 0, 0, family="bounds"),
                ])

            with patch("harness.report.run_generator_synthesis", side_effect=synthesize):
                report = run_autonomous_pipeline(
                    task, root / "work", seconds=1800, max_fuzzer_cases=0,
                    max_synth_iters=1, token_budget=60, rag_index=rag_index,
                )
            self.assertEqual([(vid, history) for vid, history, _ in visits], [("P-1", 0), ("P-2", 0), ("P-1", 1)])
            self.assertEqual(len({identity for _, _, identity in visits}), 1)
            self.assertEqual(report["token_budget"]["committed_total_tokens"], 60)

    def test_python_fence_and_literal_metadata_survive_invalid_json(self):
        content = (
            "```json\n{'family': 'boundary', 'parameters': {'n': 3}}\n```\n"
            "```python\ndef generate(rng):\n    return ['3\\n']\n```"
        )
        parsed, usage = _parse_generator_reply({
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 11},
        })
        self.assertEqual(parsed["family"], "boundary")
        self.assertEqual(parsed["parameters"], {"n": 3})
        self.assertIn("def generate", parsed["generator_py"])
        self.assertEqual(usage.total_tokens, 28)

    def test_request_timeout_charges_prompt_only(self):
        with TemporaryDirectory() as tmp:
            task = _task(Path(tmp))
            profile, _ = load_declarative_profile(task, "P")
            budget = TokenBudget(total_limit=20_000)
            runner = SimpleNamespace(get_limits=lambda _: SimpleNamespace(cpu_seconds=2))
            ref, variant = "print(input())", "print(0)"
            with patch("harness.strategies.generator_synthesis.call_qwen", side_effect=TimeoutError("timeout")):
                result = run_generator_synthesis(
                    "P", "P-1", "Read an integer", ref, variant, analyze_variant(ref, variant, "py"),
                    profile, runner, open_versions=["P-1"], budget=budget, max_iterations=1,
                )
        self.assertIn("API error", result.iterations[0].error)
        self.assertEqual(budget.calls, 1)
        self.assertGreater(budget.committed_input, 0)
        self.assertEqual(budget.committed_output, 0)
        self.assertEqual(budget.reserved_output, 0)
