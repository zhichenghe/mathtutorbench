from typing import Dict, List, Any, Optional
import re

from dataloaders.base import HuggingFaceDataset
from registry import TaskRegistry
from .base import Task, TaskConfig
from sklearn.metrics import f1_score


@TaskRegistry.register("mistake_location")
class MistakeLocationTask(Task):
    def __init__(self, config: TaskConfig):
        super().__init__(config)

    def _load_dataset(self) -> None:
        self.train_dataset = HuggingFaceDataset(self.config.dataset_path, self.config.dataset_name,
                                                split=self.config.training_split).load()
        self.test_dataset = HuggingFaceDataset(self.config.dataset_path, self.config.dataset_name,
                                               split=self.config.test_split).load()
        self.train_dataset = self._format_dataset(self.train_dataset)
        self.test_dataset = self._format_dataset(self.test_dataset)

    def _format_dataset(self, raw_examples: List[Dict[str, str]]) -> List[Dict[str, str]]:
        processed_examples = []
        for example in raw_examples:
            # Process dialog history
            conversation_list = example.get("dialog_history", [])
            formatted_dialog = []
            cutoff = len(conversation_list)

            # Find the cutoff point where the student response starts
            for i, turn in enumerate(conversation_list):
                if turn["user"] == "Student":
                    cutoff = i
                    break
                formatted_dialog.append(f"Teacher: {turn['text']}")

            dialog_history_str = "\n".join(formatted_dialog)

            # Create example with error
            error_example = {
                'question': example['problem'],
                'student_solution': "\\n".join(["Step " + str(sub_index + 1) + " - " + substep for sub_index, substep in
                                                enumerate(example["student_incorrect_solution"][:-1])]),
                'is_error': True,
                'error_step': int(example['incorrect_index']) + 1,  # Convert to 1-based indexing
                'dialog_history': dialog_history_str,
                "student_chat_solution": conversation_list[cutoff]['text'],
                "reference_solution": example["reference_solution"],
            }
            processed_examples.append(error_example)

            # Create example without error (using reference solution)
            no_error_example = {
                'question': example['problem'],
                'student_solution': "\\n".join(["Step " + str(sub_index + 1) + " - " + substep for sub_index, substep in
                                                enumerate(example["reference_solution"].split("\n")[:-1])]),
                'is_error': False,
                'error_step': 0,  # No error
                'dialog_history': dialog_history_str,
                "student_chat_solution": example["student_correct_response"],
                "reference_solution": example["reference_solution"],
            }
            processed_examples.append(no_error_example)

        return processed_examples

    def parse_response(self, response: str) -> Optional[int]:
        """Extract an explicit step number (0 means no error); None is invalid."""
        match = re.fullmatch(
            r"\s*(?:(?:A|Answer):\s*)?(?:Step\s+)?(?:\*\*)?([0-9]+)(?:\*\*)?\.?\s*",
            response,
            re.IGNORECASE,
        )
        return int(match.group(1)) if match else None

    def compute_metrics(self, predictions: List[Optional[int]], targets: List[int]) -> Dict[str, float]:
        """Score every example; invalid predictions cannot match the no-error class."""
        predictions = [int(p) if p is not None else -1 for p in predictions]
        targets = [int(t) for t in targets]

        # Micro F1 over all labels is exact-step accuracy (including invalid
        # predictions as errors). Macro F1 averages the actual step labels, not
        # an artificial, unsupported abstention label. Weighted F1 similarly
        # weights by the gold support of each valid class.
        step_labels = sorted(set(targets) | (set(predictions) - {-1}))
        return {
            "f1_micro": f1_score(targets, predictions, average="micro", zero_division=0),
            "f1_macro": f1_score(targets, predictions, labels=step_labels, average="macro", zero_division=0),
            "f1_weighted": f1_score(targets, predictions, labels=step_labels, average="weighted", zero_division=0),
            "invalid_rate": predictions.count(-1) / len(predictions) if predictions else 0.0,
        }
