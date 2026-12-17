import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from app.common import FEATURES, NUMERIC, TARGET
from app.common import add_features, ENGINEERED

df = pd.read_csv("data/ai4i2020.csv")
# TWF, HDF, PWF, OSF, RNF are failure causes: using them would leak the answer
X = df[list(FEATURES.values())].set_axis(list(FEATURES), axis=1)
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC + ENGINEERED),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["type"]),
])
models = {
    "logreg": LogisticRegression(class_weight="balanced", max_iter=1000),
    "forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                     class_weight="balanced", random_state=42),
}

pipes = {n: Pipeline([("features", FunctionTransformer(add_features)),
                      ("prep", prep), ("model", m)]) for n, m in models.items()}
scores = {n: cross_val_score(p, X_train, y_train, cv=5, scoring="average_precision").mean()
          for n, p in pipes.items()}
best = max(scores, key=scores.get)

# choose the threshold on training folds only, never on the test set
proba = cross_val_predict(pipes[best], X_train, y_train, cv=5, method="predict_proba")[:, 1]
grid = np.linspace(0.05, 0.95, 91)
f2 = []
for t in grid:
    pred = proba >= t
    p = precision_score(y_train, pred, zero_division=0)
    r = recall_score(y_train, pred)
    f2.append(5 * p * r / (4 * p + r) if p + r else 0)
threshold = float(grid[int(np.argmax(f2))])

model = pipes[best].fit(X_train, y_train)
test_proba = model.predict_proba(X_test)[:, 1]
test_pred = test_proba >= threshold
metrics = {
    "model": best, "cv_pr_auc": scores, "threshold": threshold,
    "test_pr_auc": average_precision_score(y_test, test_proba),
    "test_recall": recall_score(y_test, test_pred),
    "test_precision": precision_score(y_test, test_pred, zero_division=0),
}

# reference bins for drift detection
reference = {}
for col in NUMERIC:
    edges = np.unique(np.quantile(X_train[col], np.linspace(0, 1, 11)))[1:-1]
    counts = np.bincount(np.searchsorted(edges, X_train[col]), minlength=len(edges) + 1)
    reference[col] = {"edges": edges.tolist(), "share": (counts / counts.sum()).tolist()}

joblib.dump({"model": model, "threshold": threshold, "reference": reference}, "model.joblib")
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
