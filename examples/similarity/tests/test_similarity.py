"""Run after installing this project with its test extra."""

import pytest

import tabkit as tk


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_model(task):
    tk.load_plugin("similarity")
    tk.check_model("Similarity", task)
