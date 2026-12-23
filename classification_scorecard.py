"""Binary classification metrics without external dependencies."""
import json
from math import sqrt


def scorecard(y_true, y_pred):
    """Compute confusion counts and metrics for binary labels 0/1."""
    actual, predicted = list(y_true), list(y_pred)
    if not actual or len(actual) != len(predicted):
        raise ValueError("provide equally sized, nonempty sequences")
    if any(type(x) not in (int, bool) or x not in (0, 1)
           for x in actual + predicted):
        raise ValueError("labels must be integers 0/1 or booleans")
    tp = sum(a == p == 1 for a, p in zip(actual, predicted))
    tn = sum(a == p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))

    def ratio(num, den):
        return num / den if den else None

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(actual),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (
            (recall + specificity) / 2
            if recall is not None and specificity is not None else None
        ),
        "mcc": ratio(tp * tn - fp * fn, sqrt(
            (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        )),
    }


if __name__ == "__main__":
    print(json.dumps(scorecard([1, 0, 1, 0], [1, 0, 0, 1]), indent=2))
