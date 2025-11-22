# app/schemas.py
from pydantic import BaseModel, Field

class IrisInput(BaseModel):
    # Field allows us to add metadata and validation
    sepal_length: float = Field(..., gt=0, description="Longueur du sépale (cm)")
    sepal_width: float = Field(..., gt=0, description="Largeur du sépale (cm)")
    petal_length: float = Field(..., gt=0, description="Longueur du pétale (cm)")
    petal_width: float = Field(..., gt=0, description="Largeur du pétale (cm)")

    # Config d'exemple pour la documentation Swagger UI
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            ]
        }
    }

class PredictionOutput(BaseModel):
    model: str
    prediction: int
    label: str