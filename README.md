# Classification Scorecard

Accuracy alone doesn't tell you whether a classifier missed positives or confused too many negatives. Inspect the confusion counts and related metrics without installing an ML library.

```python
from classification_scorecard import scorecard

result = scorecard([1, 0, 1, 0], [1, 0, 0, 1])
print(result["precision"])     # 0.5
print(result["mcc"])           # 0.0
```

The classifier above has one true positive, true negative, false positive and false negative each. Its accuracy, precision, recall, specificity, F1 and balanced accuracy are all 0.5; the Matthews correlation coefficient is 0.

Inputs are equally sized, nonempty sequences of integer 0/1 labels or booleans. Positive is 1. Undefined ratios return `None` rather than silently counting them as zero.

Run the same example from a checkout with Python 3.10+:

```bash
python classification_scorecard.py
python -m unittest -v
```

Binary hard labels only; this doesn't estimate probabilities, ROC-AUC, optimal decision thresholds or confidence intervals. All observations carry equal weight. Evaluate on data not used for model fitting.

MIT license.
