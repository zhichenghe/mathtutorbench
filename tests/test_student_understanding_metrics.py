import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from tasks.mistake_location import MistakeLocationTask
from tasks.solution_correctness import SolutionCorrectnessTask


class TestStudentUnderstandingMetrics(unittest.TestCase):
    def test_invalid_response_is_not_a_verdict(self):
        task = SolutionCorrectnessTask.__new__(SolutionCorrectnessTask)
        for text in ("", "I am unsure", "Not enough information.", "Yesterday", "No idea.", "Yes or no"):
            with self.subTest(text=text):
                self.assertIsNone(task.parse_response(text))
        self.assertIs(task.parse_response("Yes"), True)
        self.assertIs(task.parse_response("No, the answer is correct, not yes."), False)
        self.assertIs(task.parse_response("YES."), True)
        self.assertIs(task.parse_response("Answer: No"), False)
        self.assertIs(task.parse_response("  **Yes**  "), True)

    def test_invalid_response_is_not_step_zero_or_an_incidental_number(self):
        task = MistakeLocationTask.__new__(MistakeLocationTask)
        for text in ("", "I am unsure", "-1", "2.5", "The answer is 3, not 4"):
            with self.subTest(text=text):
                self.assertIsNone(task.parse_response(text))
        self.assertEqual(task.parse_response("0"), 0)
        self.assertEqual(task.parse_response("Step 10"), 10)
        self.assertEqual(task.parse_response("2."), 2)
        self.assertEqual(task.parse_response("**2**"), 2)

    def test_invalid_classification_counts_as_error(self):
        task = SolutionCorrectnessTask.__new__(SolutionCorrectnessTask)
        metrics = task.compute_metrics([True, None, False, None], ["Yes", "Yes", "No", "No"])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        self.assertEqual(metrics["invalid_rate"], 0.5)

    def test_invalid_localization_counts_as_error_without_extra_macro_class(self):
        task = MistakeLocationTask.__new__(MistakeLocationTask)
        metrics = task.compute_metrics([0, None, 2, None], ["0", "0", "2", "2"])
        self.assertEqual(metrics["f1_micro"], 0.5)
        self.assertAlmostEqual(metrics["f1_macro"], 2 / 3)
        self.assertAlmostEqual(metrics["f1_weighted"], 2 / 3)
        self.assertEqual(metrics["invalid_rate"], 0.5)

    def test_valid_prediction_metrics_are_unchanged(self):
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        correctness = SolutionCorrectnessTask.__new__(SolutionCorrectnessTask)
        location = MistakeLocationTask.__new__(MistakeLocationTask)
        for preds in product((False, True), repeat=4):
            gold = (False, True, False, True)
            actual = correctness.compute_metrics(list(preds), ["No", "Yes", "No", "Yes"])
            self.assertAlmostEqual(actual["accuracy"], accuracy_score(gold, preds))
            self.assertAlmostEqual(actual["precision"], precision_score(gold, preds, zero_division=0))
            self.assertAlmostEqual(actual["recall"], recall_score(gold, preds, zero_division=0))
            self.assertAlmostEqual(actual["f1"], f1_score(gold, preds, zero_division=0))
            self.assertEqual(actual["invalid_rate"], 0.0)
        for preds in product((0, 1, 2), repeat=3):
            for average in ("micro", "macro", "weighted"):
                gold = (0, 1, 2)
                actual = location.compute_metrics(list(preds), list(gold))
                self.assertAlmostEqual(
                    actual["f1_" + average],
                    f1_score(gold, preds, average=average, zero_division=0),
                )
                self.assertEqual(actual["invalid_rate"], 0.0)

    def _run_main(self, replies):
        # Entirely synthetic record; no benchmark dataset or model is used.
        import main

        synthetic = {
            "problem": "What is 2 + 3?",
            "dialog_history": [
                {"user": "Teacher", "text": "Can you add these numbers?"},
                {"user": "Student", "text": "I got 2."},
            ],
            "student_incorrect_solution": ["2 + 3 = 2", "2"],
            "incorrect_index": 0,
            "reference_solution": "2 + 3 = 5\n5",
            "student_correct_response": "I got 5.",
        }
        model = Mock()
        model.generate.side_effect = replies
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "main.py",
                "--tasks", "student_solution_correctness.yaml,mistake_location.yaml",
                "--provider", "completion_api",
                "--model_args", "model=synthetic",
                "--output", tmp,
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(main, "create_llm_model", return_value=model),
                patch("dataloaders.base.HuggingFaceDataset.load", return_value=[synthetic] * 4),
            ):
                main.main()
            self.assertEqual(model.generate.call_count, 16)
            return yaml.safe_load(Path(tmp, "results-synthetic.yaml").read_text())

    def test_cli_non_answer_has_no_credit_on_paired_examples(self):
        results = self._run_main(["I am unsure"] * 16)
        correctness = results["solution_correctness"]
        location = results["mistake_location"]
        self.assertEqual(correctness["accuracy"], 0.0)
        self.assertEqual(correctness["f1"], 0.0)
        self.assertEqual(correctness["invalid_rate"], 1.0)
        self.assertEqual(location["f1_micro"], 0.0)
        self.assertEqual(location["f1_macro"], 0.0)
        self.assertEqual(location["f1_weighted"], 0.0)
        self.assertEqual(location["invalid_rate"], 1.0)

    def test_cli_valid_answers_keep_perfect_scores(self):
        results = self._run_main(["Yes", "No"] * 4 + ["1", "0"] * 4)
        for key in ("accuracy", "precision", "recall", "f1"):
            self.assertEqual(results["solution_correctness"][key], 1.0)
        for key in ("f1_micro", "f1_macro", "f1_weighted"):
            self.assertEqual(results["mistake_location"][key], 1.0)
        self.assertEqual(results["solution_correctness"]["invalid_rate"], 0.0)
        self.assertEqual(results["mistake_location"]["invalid_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
