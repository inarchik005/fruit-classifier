"""Recompute test metrics from a saved predictions file, without running the model.

Usage:
    python recompute_metrics.py outputs/predictions/resnet18_ft_aug_s0.csv
"""
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

CLASSES = ["apple", "banana", "lemon", "orange", "tomato"]

df = pd.read_csv(sys.argv[1])
y_true, y_pred = df["true"], df["pred"]

print("images:   ", len(df))
print("accuracy: ", round(accuracy_score(y_true, y_pred), 4))
print("macro-F1: ", round(f1_score(y_true, y_pred, average="macro", labels=CLASSES), 4))
print("per-class F1:")
for c, f in zip(CLASSES, f1_score(y_true, y_pred, average=None, labels=CLASSES)):
    print(f"  {c:7s} {f:.4f}")
print("confusion matrix (rows = true, columns = predicted):")
print(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CLASSES), index=CLASSES, columns=CLASSES))
