"""Label helpers for evaluation scripts."""

from __future__ import annotations


def trained_label_id(label: str, all_scores: dict[str, float], label2id: dict[str, int]) -> int:
    """Map a classifier result to the id of a trained class.

    ``EventClassifier.classify`` returns the pseudo-label "Other" when the top
    probability is below its confidence threshold. "Other" is not a trained
    class, so it has no entry in ``label2id``; evaluation falls back to the
    highest-scoring trained class (raw argmax), as the training script does.
    """
    label_id = label2id.get(label)
    if label_id is not None:
        return label_id
    return max(label2id.values(), key=lambda i: all_scores[_name_of(i, label2id)])


def _name_of(label_id: int, label2id: dict[str, int]) -> str:
    return next(name for name, i in label2id.items() if i == label_id)
