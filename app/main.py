import os
import sqlite3
from contextlib import closing
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .common import NUMERIC
from pathlib import Path
from fastapi.responses import FileResponse

DB = os.getenv("DB_PATH", "predictions.db")
bundle = joblib.load(os.getenv("MODEL_PATH", "model.joblib"))
app = FastAPI(title="Machine Failure Prediction")

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

def db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY, ts TEXT DEFAULT CURRENT_TIMESTAMP,
        air_temp REAL, process_temp REAL, rpm REAL, torque REAL,
        tool_wear REAL, type TEXT, probability REAL, failure INTEGER)""")
    return closing(con)


class Reading(BaseModel):
    air_temp: float = Field(gt=200, lt=400, examples=[300.0])
    process_temp: float = Field(gt=200, lt=400, examples=[310.0])
    rpm: float = Field(gt=0, examples=[1500])
    torque: float = Field(ge=0, examples=[40.0])
    tool_wear: float = Field(ge=0, examples=[100])
    type: Literal["L", "M", "H"]


@app.post("/predict")
def predict(r: Reading):
    row = r.model_dump()
    p = float(bundle["model"].predict_proba(pd.DataFrame([row]))[0, 1])
    failure = p >= bundle["threshold"]
    with db() as con, con:
        con.execute(
            f"INSERT INTO predictions ({','.join(row)},probability,failure) "
            f"VALUES ({','.join('?' * (len(row) + 2))})",
            [*row.values(), p, int(failure)])
    return {"probability": round(p, 4), "failure": failure}


@app.get("/drift")
def drift(window: int = 500):
    window = max(1, min(window, 5000))
    with db() as con:
        df = pd.read_sql("SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                         con, params=(window,))
    if len(df) < 100:
        return {"status": "not enough data", "rows": len(df)}
    result = {}
    for col in NUMERIC:
        ref = bundle["reference"][col]
        edges = ref["edges"]
        counts = np.bincount(np.searchsorted(edges, df[col]), minlength=len(edges) + 1)
        now = np.clip(counts / counts.sum(), 1e-4, None)
        old = np.clip(ref["share"], 1e-4, None)
        psi = float(np.sum((now - old) * np.log(now / old)))
        result[col] = {"psi": round(psi, 3), "drifted": psi > 0.2}
    return {"rows": len(df), "features": result}
