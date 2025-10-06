# app.py
from fastapi import FastAPI
from pydantic import BaseModel

import numpy as np

app = FastAPI()


class InputData(BaseModel):
    features: list


@app.post("/predict")
def predict(data: InputData):
    x = np.array(data.features)
    pred = int(x[:3].sum() > 1)
    return {"prediction": pred}
