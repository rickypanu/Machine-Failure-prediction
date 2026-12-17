# Machine Failure Prediction

Predicts machine failure from sensor readings, using the synthetic AI4I 2020 dataset (UCI).

## Run
1. Download the AI4I 2020 Predictive Maintenance CSV from the UCI ML Repository and save it as `data/ai4i2020.csv`.
2. `pip install -r requirements.txt`
3. `python train.py`
4. `python -m pytest`
5. `uvicorn app.main:app --reload`, then open http://127.0.0.1:8000/docs

## Design choices
- Failure-cause columns are dropped to avoid leakage.
- Models are compared by PR-AUC because failures are rare.
- The decision threshold favours recall (F2) and is chosen without the test set.
- `/drift` computes PSI for recent inputs; above 0.2 is flagged.

## Results
Add the numbers from `metrics.json` here.

## Deploy (Render)
Commit `model.joblib`. Build: `pip install -r requirements.txt`. Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
Pin the package versions you trained with. SQLite logs are lost on redeploy unless you use a persistent disk or hosted database.
