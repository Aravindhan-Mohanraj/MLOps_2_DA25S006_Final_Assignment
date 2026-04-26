"""Unit tests — data preprocessing functions."""

import pandas as pd
import pytest

from src.data.preprocess import clean_text, encode_labels


def test_clean_text_strips_whitespace():
    assert clean_text("  hello   world  ") == "hello world"


def test_clean_text_removes_newlines():
    result = clean_text("hello\nworld\ttab")
    assert "\n" not in result
    assert "\t" not in result


def test_clean_text_non_string_returns_empty():
    assert clean_text(None) == ""
    assert clean_text(123) == ""


def test_encode_labels_maps_correctly():
    label_map = {"Good Fit": 0, "Potential Fit": 1, "Not Fit": 2}
    df = pd.DataFrame({"label": ["Good Fit", "Not Fit", "Potential Fit"]})
    result = encode_labels(df, label_map)
    assert list(result["label_id"]) == [0, 2, 1]


def test_encode_labels_drops_unknown():
    label_map = {"Good Fit": 0, "Potential Fit": 1, "Not Fit": 2}
    df = pd.DataFrame({"label": ["Good Fit", "Unknown Label"]})
    result = encode_labels(df, label_map)
    assert len(result) == 1
    assert result.iloc[0]["label_id"] == 0
