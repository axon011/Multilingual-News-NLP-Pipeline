"""CPU-only test for the evaluation label mapping (regression: KeyError on "Other")."""

from src.evaluation.labels import trained_label_id

LABEL2ID = {"Political": 0, "Economic": 1, "Sports": 2, "Technology": 3}


def test_trained_label_passes_through():
    scores = {"Political": 0.1, "Economic": 0.1, "Sports": 0.7, "Technology": 0.1}
    assert trained_label_id("Sports", scores, LABEL2ID) == 2


def test_other_falls_back_to_best_trained_class():
    # Below the confidence threshold the classifier reports "Other"; the old
    # evaluate.py did LABEL2ID["Other"] and raised KeyError here.
    scores = {"Political": 0.2, "Economic": 0.5, "Sports": 0.2, "Technology": 0.1}
    assert trained_label_id("Other", scores, LABEL2ID) == 1
