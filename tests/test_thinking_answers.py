import unittest
from types import SimpleNamespace
from unittest.mock import patch

from models.completion_api import CompletionAPI, LLMConfig


class ThinkingAnswerTest(unittest.TestCase):
    def generate(self, text, *, chat=False, reason="length", reasoning=None):
        config = LLMConfig(provider="completion_api", model="test", is_chat=chat, enable_thinking=True)
        with patch("models.completion_api.OpenAI") as client:
            model = CompletionAPI(config)
            if chat:
                endpoint = client.return_value.chat.completions
                message = SimpleNamespace(content=text, reasoning_content=reasoning)
                choice = SimpleNamespace(message=message, finish_reason=reason)
            else:
                endpoint = client.return_value.completions
                choice = SimpleNamespace(text=text, finish_reason=reason)
            endpoint.create.return_value = SimpleNamespace(choices=[choice])
            return model.generate(messages=[], system_prompt="Solve.", stop=["Student:"])

    def test_unfinished_prefilled_trace_is_not_an_answer(self):
        # The opening <think> is already in the prompt for /v1/completions.
        self.assertEqual(self.generate("An intermediate result is 42"), "")

    def test_unfinished_inline_chat_trace_is_not_an_answer(self):
        self.assertEqual(self.generate("  <think>Try step 2", chat=True), "")

    def test_closed_trace_keeps_visible_answer_even_at_token_limit(self):
        self.assertEqual(self.generate("Student: 2</think> 7 Student: 9"), "7")

    def test_untagged_chat_answer_is_preserved(self):
        self.assertEqual(self.generate("7", chat=True, reason="stop"), "7")

    def test_separate_reasoning_uses_only_visible_content(self):
        self.assertEqual(self.generate("7 Student: 9", chat=True, reasoning="try 2"), "7")
        self.assertEqual(self.generate(None, chat=True, reasoning="try 2"), "")
