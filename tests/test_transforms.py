"""Tests for data transformation utilities."""

import pytest

from src.data.transforms import preprocess_data


class TestPreprocessData:
    def test_basic_template(self):
        data = {"input": "What is AI?", "output": "AI is artificial intelligence."}
        prompt, response = preprocess_data(
            data,
            input_template="User: {}\nAssistant: ",
            input_key="input",
            output_key="output",
        )
        assert prompt == "User: What is AI?\nAssistant: "
        assert response == "AI is artificial intelligence."

    def test_no_template(self):
        data = {"input": "Hello", "output": "World"}
        prompt, response = preprocess_data(
            data,
            input_template=None,
            input_key="input",
            output_key="output",
        )
        assert prompt == "Hello"
        assert response == "World"

    def test_pretrain_mode_no_output(self):
        data = {"text": "Some pretraining text."}
        prompt, response = preprocess_data(
            data,
            input_template=None,
            input_key="text",
            output_key=None,
        )
        assert prompt == "Some pretraining text."
        assert response == ""

    def test_custom_keys(self):
        data = {"question": "Why?", "answer": "Because."}
        prompt, response = preprocess_data(
            data,
            input_template="Q: {}\nA: ",
            input_key="question",
            output_key="answer",
        )
        assert prompt == "Q: Why?\nA: "
        assert response == "Because."
