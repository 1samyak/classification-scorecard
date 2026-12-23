# Classification Scorecard

Inspect a binary classifier using a confusion matrix, precision, recall,
specificity, F1, balanced accuracy and Matthews correlation coefficient.
No third-party packages or input files required.

## Quick start (Python 3.10+)

    python classification_scorecard.py
    python -m unittest -v

    from classification_scorecard import scorecard
    result = scorecard([1, 0, 1, 0], [1, 0, 0, 1])
    print(result["precision"])  # 0.5

The positive class is 1. Undefined ratios return `None` instead of silently
substituting zero. Inputs must contain only integer 0/1 values or booleans.

## Scope

Binary hard labels only: this does not calculate ROC-AUC or select a probability
threshold. Metrics are unweighted and describe observed predictions, not
causal performance or uncertainty. Keep a held-out set separate.

MIT License.
