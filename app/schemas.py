from pydantic import BaseModel

class PredictionOut(BaseModel):
    label: str
    probability: float   # P(pneumonia)
    confidence: float    # confidence for the predicted label
