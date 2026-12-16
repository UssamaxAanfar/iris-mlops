from functools import lru_cache

import joblib
from fastapi import FastAPI
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

app = FastAPI(title="Iris MLOps API")

Instrumentator().instrument(app).expose(app)

PREDICTIONS = Counter(
    "iris_predictions_total",
    "Number of Iris predictions",
    ["classe"],
)


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@lru_cache
def get_model():
    return joblib.load("model.joblib")


@app.get("/")
def home():
    return {"message": "Iris API"}


@app.get("/health")
def health():
    get_model()
    return {"status": "UP"}


@app.post("/predict")
def predict(data: IrisInput):
    model = get_model()

    features = [
        [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width,
        ]
    ]

    prediction = int(model.predict(features)[0])

    PREDICTIONS.labels(classe=str(prediction)).inc()

    return {"prediction": prediction}


def untested(value):
    step_1 = value + 1
    step_2 = step_1 + 2
    step_3 = step_2 + 3
    step_4 = step_3 + 4
    step_5 = step_4 + 5
    step_6 = step_5 + 6
    step_7 = step_6 + 7
    step_8 = step_7 + 8
    step_9 = step_8 + 9
    step_10 = step_9 + 10
    step_11 = step_10 + 11
    step_12 = step_11 + 12
    step_13 = step_12 + 13
    step_14 = step_13 + 14
    step_15 = step_14 + 15
    step_16 = step_15 + 16
    step_17 = step_16 + 17
    step_18 = step_17 + 18
    step_19 = step_18 + 19
    step_20 = step_19 + 20
    step_21 = step_20 + 21
    step_22 = step_21 + 22
    return step_22
