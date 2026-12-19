# Machine Failure Prediction

Predicts whether a machine is likely to fail from its sensor readings, served through a FastAPI app.

**Live demo:** https://machine-failure-prediction-81v0.onrender.com
**API docs:** https://machine-failure-prediction-81v0.onrender.com/docs

## Features
- Web page and REST API for predictions
- Every prediction logged to SQLite
- Input drift detection using PSI (Population Stability Index)
- API tests with pytest

## Tech stack
Python, pandas, scikit-learn, FastAPI, SQLite, HTML/CSS/JavaScript, Render

## Dataset
[AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI). It is synthetic data with 10,000 readings, of which about 3.4% are failures.

## Approach
- Dropped the failure-type columns (TWF, HDF, PWF, OSF, RNF) to avoid data leakage.
- Compared logistic regression and random forest using 5-fold cross-validated PR-AUC, as failures are rare.
- Added physics-based features: power (torque × angular speed), temperature difference, and strain (torque × tool wear).
- Chose the decision threshold by F2 score on training data only.

## Results (random forest)
| Metric | Raw features | With engineered features |
|---|---|---|
| CV PR-AUC | 0.71 | **0.88** |
| Test PR-AUC | 0.73 | **0.87** |
| Test recall | 0.81 | **0.81** |
| Test precision | 0.50 | **0.93** |

## API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Failure probability for one reading |
| GET | `/drift` | PSI of recent inputs against training data (needs 100+ predictions) |

## Run locally
1. Save the dataset CSV as `data/ai4i2020.csv`.
2. Run:
```bash
pip install -r requirements.txt
python train.py
python -m pytest
uvicorn app.main:app --reload
```
3. Open http://127.0.0.1:8000

## Limitations
- The data is synthetic, so results may not carry over to real machines.
- SQLite logs on Render are lost on restart or redeploy unless a persistent disk is used.

## Limitations
- The data is synthetic, so results may not carry over to real machines.
- Only 68 failures are in the test set, so metrics like recall (55 of 68) can shift noticeably with a different split.
- The decision threshold and engineered features were tuned on this one dataset and would need re-tuning on real data.
- Each reading is scored on its own. There is no time-series history, which real maintenance data would have.
- The drift check covers the five numeric features, not machine type, and flags drift without retraining the model.
- SQLite logs on Render are lost on restart or redeploy unless a persistent disk is used.